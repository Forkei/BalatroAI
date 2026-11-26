"""Self-play + replay buffer + AlphaZero-style training step.

One iteration:
  1. Play `games_per_iter` full games; at every multi-action decision the fair
     Gumbel-MCTS (search.py) picks the move on the TRUE env, recording
     (obs, masks, candidate action-structs, improved-policy target).
  2. After each game, fill every decision's value target with the discounted
     return-to-go actually received (Monte-Carlo, gamma-discounted).
  3. Train the SAME net toward those targets: policy = cross-entropy to the
     MCTS improved policy over the candidate actions; value = MSE to the
     return-to-go.

Warm-started from the PPO checkpoint (the net is reused verbatim: same
BalatroPolicy, same factored heads + value head). Single-box-ready but runs on
CPU at small scale for correctness.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from common import OBS_SPECS, MASK_SPECS, to_torch
from search import MCTS
import balatro_env as be


def play_game(mcts: MCTS, seed, *, max_steps: int = 400, gamma: float = 0.999):
    """Play one full game with `mcts` on a fresh TRUE env. Returns
    (decisions, info) with value targets filled."""
    env = be.BalatroEnv(mcts.env_config)
    env.reset(seed)
    decisions, dec_step, step_rewards = [], [], []
    steps = 0
    info = env.info()
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        if len(legal) == 1:
            _, r, _t, _tr, _m, info = env.step(legal[0])
            step_rewards.append(r)
            steps += 1
            continue
        s = env.clone_state()
        action, dec, _v = mcts.run(s)
        _, r, _t, _tr, _m, info = env.step(action)
        step_rewards.append(r)
        if dec is not None:
            decisions.append(dec)
            dec_step.append(len(step_rewards) - 1)
        steps += 1

    # Discounted return-to-go for every real step.
    G = np.zeros(len(step_rewards) + 1)
    for t in reversed(range(len(step_rewards))):
        G[t] = step_rewards[t] + gamma * G[t + 1]
    for dec, idx in zip(decisions, dec_step):
        dec.value_target = float(G[idx])

    final = env.info()
    return decisions, {
        "ante": final.get("final_ante", final.get("ante", 0)),
        "won": bool(final.get("final_won", final.get("won", False))),
        "steps": steps,
        "n_decisions": len(decisions),
        "return": float(G[0]) if len(step_rewards) else 0.0,
    }


class ReplayBuffer:
    def __init__(self, capacity: int = 20000):
        self.capacity = capacity
        self.data: list = []

    def add(self, decisions):
        self.data.extend(decisions)
        if len(self.data) > self.capacity:
            self.data = self.data[-self.capacity:]

    def __len__(self):
        return len(self.data)

    def sample(self, n):
        idx = np.random.randint(0, len(self.data), size=min(n, len(self.data)))
        return [self.data[i] for i in idx]


def _collate(decisions, device):
    """Flatten a batch of ragged-candidate decisions for policy.evaluate.

    Each decision contributes k_d rows (one per candidate action); every row of
    a decision shares that decision's obs/mask. Returns the batched tensors plus
    a segment id per row (which decision it belongs to) and the flat pi target.
    """
    obs_rows = {k: [] for k in OBS_SPECS}
    mask_rows = {k: [] for k in MASK_SPECS}
    st = {k: [] for k in ("a_type", "a_sub", "a_ptr", "a_ntgt")}
    st_tgt = []
    pi, seg, value_targets = [], [], []
    first_row = []
    row = 0
    for di, d in enumerate(decisions):
        k = len(d.structs["a_type"])
        first_row.append(row)
        for _ in range(k):
            for key in OBS_SPECS:
                obs_rows[key].append(d.obs[key])
            for key in MASK_SPECS:
                mask_rows[key].append(d.masks[key])
            seg.append(di)
        for key in st:
            st[key].append(np.asarray(d.structs[key]))
        st_tgt.append(np.asarray(d.structs["a_tgt"]))
        pi.append(np.asarray(d.pi))
        value_targets.append(d.value_target)
        row += k

    obs = {k: to_torch({k: np.stack(v)}, {k: OBS_SPECS[k]}, device)[k]
           for k, v in obs_rows.items()}
    masks = {k: to_torch({k: np.stack(v)}, {k: MASK_SPECS[k]}, device)[k]
             for k, v in mask_rows.items()}
    actions = {
        "a_type": torch.as_tensor(np.concatenate(st["a_type"]), device=device),
        "a_sub": torch.as_tensor(np.concatenate(st["a_sub"]), device=device),
        "a_ptr": torch.as_tensor(np.concatenate(st["a_ptr"]), device=device),
        "a_ntgt": torch.as_tensor(np.concatenate(st["a_ntgt"]), device=device),
        "a_tgt": torch.as_tensor(np.concatenate(st_tgt, axis=0), device=device),
    }
    return (obs, masks, actions,
            torch.as_tensor(np.array(seg), device=device, dtype=torch.long),
            torch.as_tensor(np.concatenate(pi), device=device, dtype=torch.float32),
            torch.as_tensor(np.array(value_targets), device=device, dtype=torch.float32),
            torch.as_tensor(np.array(first_row), device=device, dtype=torch.long))


def _seg_logsoftmax(logp, seg, n_dec):
    """Per-decision log-softmax over its candidate rows. `logp` are policy
    log-probs (<=0), so exp is in (0,1] — no max-subtraction needed."""
    ez = torch.exp(logp)
    denom = torch.zeros(n_dec, device=logp.device).index_add_(0, seg, ez)
    return logp - torch.log(denom.clamp_min(1e-30))[seg]


def train_step(policy, optim, decisions, device, *, vf_coef: float = 0.5,
               max_grad_norm: float = 0.5, ref_policy=None, kl_coef: float = 0.0):
    """One gradient step of AlphaZero policy+value distillation.

    Anti-forgetting (docs/BATCHED_MCTS.md §4): when `ref_policy` (a frozen net,
    typically run3_best) and `kl_coef>0` are given, add a KL trust region
    KL(ref || current) over each decision's candidate set — keeps the net from
    drifting off the reference's competence while it learns the MCTS targets.
    Defaults (ref_policy=None, kl_coef=0) reproduce the original step exactly."""
    policy.train()
    obs, masks, actions, seg, pi, vtarg, first_row = _collate(decisions, device)
    ev = policy.evaluate(obs, masks, actions)
    logp = ev["logp"].float()                       # (K,) per candidate row
    value = ev["value"].float()                     # (K,) shared within a decision

    n_dec = len(decisions)
    # Policy loss: cross-entropy to the MCTS improved policy per decision,
    #   L_pi = mean_d [ -sum_j pi_dj * logp_dj ].
    weighted = -(pi * logp)
    pi_loss_per_dec = torch.zeros(n_dec, device=device).index_add_(0, seg, weighted)
    pi_loss = pi_loss_per_dec.mean()

    # Value loss: one prediction per decision (value is identical across a
    # decision's rows; take the first row).
    v_pred = value[first_row]
    v_loss = F.mse_loss(v_pred, vtarg)

    loss = pi_loss + vf_coef * v_loss

    kl_loss_val = 0.0
    if ref_policy is not None and kl_coef > 0.0:
        logq = _seg_logsoftmax(logp, seg, n_dec)
        with torch.no_grad():
            ref_logp = ref_policy.evaluate(obs, masks, actions)["logp"].float()
            logq_ref = _seg_logsoftmax(ref_logp, seg, n_dec)
            r = torch.exp(logq_ref)
        kl_row = r * (logq_ref - logq)              # KL(ref || current) per row
        kl_per_dec = torch.zeros(n_dec, device=device).index_add_(0, seg, kl_row)
        kl_loss = kl_per_dec.mean()
        loss = loss + kl_coef * kl_loss
        kl_loss_val = float(kl_loss.item())

    optim.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
    optim.step()
    policy.eval()
    return {
        "loss": float(loss.item()),
        "pi_loss": float(pi_loss.item()),
        "v_loss": float(v_loss.item()),
        "kl_loss": kl_loss_val,
        "grad_norm": float(gn),
        "n_rows": int(logp.shape[0]),
    }
