"""Gumbel-AlphaZero MCTS over the real Balatro engine, with information-set
determinization for correct hidden-information play.

Structure (research/03 §4, Danihelka et al. "Policy improvement by planning
with Gumbel", ICLR 2022):

* **Afterstate / chance structure.** Each engine action is applied to a cloned
  `Game` (the deterministic afterstate); the subsequent card draw is a chance
  event resolved by the engine from that world's draw pile. We do NOT build
  explicit chance nodes — instead we sample a fresh world per simulation
  (`env.determinize`) and let the engine resolve draws, so a decision node's
  statistics average over draw outcomes exactly as a chance node would. This is
  determinized / information-set MCTS.
* **Fairness (the whole point).** Before every simulation the root state is
  resampled into a world consistent with only the agent's observations
  (`determinize`). The search therefore cannot see the true next card or the
  true identity of a face-down card; its visit statistics — and thus the
  training policy target — carry no secret knowledge. See docs/MCTS.md.
* **Gumbel selection.** Root actions are sampled from the reused policy net,
  Gumbel noise is added to their logits, and Sequential Halving allocates the
  simulation budget; the final action and the policy-improvement target use
  `logits + σ(completedQ)`. Interior nodes use the deterministic Gumbel-MuZero
  rule `argmax_a [π'(a) − N(a)/(1+ΣN)]`.

`perfect_info=True` is the walled-off **god-mode** benchmark: it SKIPS
determinization and searches the true seeded state (true future draws, true
face-down identities). It cheats by design — it measures the theoretical
ceiling and its output must NEVER be used as a training target.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from common import (
    OBS_SPECS, MASK_SPECS, to_torch, stack_np, actions_to_dicts, action_key,
)
import balatro_env as be

MAX_TGT = 3


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


class Evaluator:
    """Batched leaf evaluator around the reused policy+value net.

    `expand` returns, for the env's current (already-determinized) state: a set
    of distinct candidate actions, their factored action-structs (for the
    training policy loss), their policy logits (= composite log-prob), and the
    value-head estimate of the return-to-go. Candidates are drawn by SAMPLING
    the policy `n_samples` times and de-duplicating — the Gumbel recipe only
    ever needs a sampled subset of the (large, factored) action space.
    """

    def __init__(self, policy, device, n_samples: int = 24):
        self.policy = policy
        self.device = device
        self.n_samples = n_samples

    # -- split around the net forward, so a batched driver can pool the forward
    #    across many concurrent games (docs/BATCHED_MCTS.md §1). `expand` is the
    #    single-stream composition and is behaviourally unchanged.
    def build_input(self, env):
        """Env-side leaf input, before the net forward: (obs, mask)."""
        return env.obs(), env.masks()

    @torch.no_grad()
    def act_batch(self, obs, mask):
        """One net forward over `n_samples` copies of a single (obs, mask).
        Returns (out_arrays, value). A batched driver concatenates these across
        games into one big forward instead of calling per game."""
        n = self.n_samples
        obs_b = to_torch(stack_np(obs, n), OBS_SPECS, self.device)
        mask_b = to_torch(stack_np(mask, n), MASK_SPECS, self.device)
        out = self.policy.act(obs_b, mask_b, greedy=False)
        arr = {k: out[k].cpu().numpy()
               for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt", "logp")}
        return arr, float(out["value"][0].item())

    def finish(self, env, obs, arr, value):
        """Post-forward: de-dup the sampled candidates and build the factored
        action-structs. Pure w.r.t. the net; `env` only used for the rare
        no-modelled-action fallback."""
        a_type, a_sub = arr["a_type"], arr["a_sub"]
        a_ptr, a_tgt, a_ntgt = arr["a_ptr"], arr["a_tgt"], arr["a_ntgt"]
        logp = arr["logp"]
        n = self.n_samples
        cons_ids = np.repeat(np.asarray(obs["consumables_id"])[None], n, axis=0)
        pack_ids = np.repeat(np.asarray(obs["pack_id"])[None], n, axis=0)
        dicts = actions_to_dicts(a_type, a_sub, a_ptr, a_tgt, a_ntgt,
                                 cons_ids, pack_ids)

        actions, logits, seen = [], [], {}
        st_type, st_sub, st_ptr, st_tgt, st_ntgt = [], [], [], [], []
        for i, d in enumerate(dicts):
            if d is None:
                continue
            k = action_key(d)
            if k in seen:
                continue
            seen[k] = 1
            actions.append(d)
            logits.append(float(logp[i]))
            st_type.append(int(a_type[i]))
            st_sub.append(int(a_sub[i]))
            st_ptr.append(int(a_ptr[i]))
            st_tgt.append(a_tgt[i].copy())
            st_ntgt.append(int(a_ntgt[i]))

        if not actions:  # fallback: no modelled action legal (rare corner)
            legal = env.legal_actions()[: max(1, n)]
            actions = list(legal)
            logits = [0.0] * len(actions)
            st_type = [int(d["type"]) for d in actions]
            st_sub = [-1] * len(actions)
            st_ptr = [int(d.get("index", -1)) for d in actions]
            st_tgt = [np.full(MAX_TGT, -1, dtype=np.int64) for _ in actions]
            st_ntgt = [len(d.get("targets", [])) for d in actions]

        structs = {
            "a_type": np.array(st_type, dtype=np.int64),
            "a_sub": np.array(st_sub, dtype=np.int64),
            "a_ptr": np.array(st_ptr, dtype=np.int64),
            "a_tgt": np.stack(st_tgt).astype(np.int64),
            "a_ntgt": np.array(st_ntgt, dtype=np.int64),
        }
        return actions, structs, np.array(logits, dtype=np.float64), value

    @torch.no_grad()
    def expand(self, env):
        """Single-stream leaf expansion = build_input -> forward -> finish."""
        obs, mask = self.build_input(env)
        arr, value = self.act_batch(obs, mask)
        return self.finish(env, obs, arr, value)


class _Node:
    __slots__ = ("expanded", "actions", "structs", "logits", "value",
                 "N", "W", "children")

    def __init__(self):
        self.expanded = False
        self.children = {}

    def expand(self, actions, structs, logits, value):
        self.actions = actions
        self.structs = structs
        self.logits = logits
        self.value = value
        m = len(actions)
        self.N = np.zeros(m, dtype=np.float64)
        self.W = np.zeros(m, dtype=np.float64)
        self.children = [None] * m
        self.expanded = True


class Decision:
    """One recorded self-play decision (a training example)."""

    __slots__ = ("obs", "masks", "structs", "pi", "value_target")

    def __init__(self, obs, masks, structs, pi):
        self.obs = obs
        self.masks = masks
        self.structs = structs      # dict of (k, ...) candidate action-structs
        self.pi = pi                # (k,) improved-policy target
        self.value_target = 0.0     # filled at episode end (return-to-go)


class MCTS:
    def __init__(self, policy, device, *, n_sim: int = 32, n_samples: int = 24,
                 gamma: float = 0.999, c_visit: float = 50.0,
                 c_scale: float = 1.0, perfect_info: bool = False,
                 target_temp: float = 1.0,
                 seed: int | None = None, env_config: dict | None = None):
        self.evaluator = Evaluator(policy, device, n_samples)
        self.n_sim = n_sim
        self.gamma = gamma
        self.c_visit = c_visit
        self.c_scale = c_scale
        # Distillation-target sharpness. 1.0 = the standard soft Gumbel target
        # (softmax(logits+sig)); with few sims that stays close to the net's own
        # prior -> a weak learning signal. <1.0 sharpens it; <=0.0 emits a HARD
        # one-hot on the search's CHOSEN action (the strongest signal — it bakes
        # in exactly the winning move-selection). Only affects the training
        # target, not which action the search plays.
        self.target_temp = target_temp
        # `perfect_info` == god-mode: the search sees the true state. NEVER
        # feed its output to training.
        self.perfect_info = perfect_info
        self.rng = np.random.default_rng(seed)
        self.env_config = env_config or {"unlock_mode": "fresh"}
        self.env = be.BalatroEnv(self.env_config)
        self.n_leaf_evals = 0

    # -- Gumbel value transforms ------------------------------------------
    def _completed_q(self, node: _Node) -> np.ndarray:
        return np.where(node.N > 0, node.W / np.maximum(node.N, 1.0), node.value)

    def _sigma(self, node: _Node, q: np.ndarray) -> np.ndarray:
        visited = node.N > 0
        if not visited.any():
            return np.zeros_like(q)
        qv = q[visited]
        lo, hi = qv.min(), qv.max()
        span = max(hi - lo, 1e-8)
        qn = (q - lo) / span
        return (self.c_visit + node.N.max()) * self.c_scale * qn

    def _interior_select(self, node: _Node) -> int:
        q = self._completed_q(node)
        improved = _softmax(node.logits + self._sigma(node, q))
        score = improved - node.N / (1.0 + node.N.sum())
        return int(np.argmax(score))

    # -- simulation --------------------------------------------------------
    def _determinize(self, env) -> None:
        if not self.perfect_info:
            env.determinize(int(self.rng.integers(1, 1 << 62)))

    def _descend(self, node: _Node, env) -> float:
        if not node.expanded:
            actions, structs, logits, value = self.evaluator.expand(env)
            node.expand(actions, structs, logits, value)
            self.n_leaf_evals += 1
            return value
        a = self._interior_select(node)
        try:
            _, r, term, trunc, _, _ = env.step(node.actions[a])
        except be.IllegalActionError:
            return node.value
        if term or trunc:
            g = r
        else:
            child = node.children[a] or _Node()
            node.children[a] = child
            g = r + self.gamma * self._descend(child, env)
        node.N[a] += 1.0
        node.W[a] += g
        return g

    def _simulate(self, root: _Node, root_state, a_idx: int) -> None:
        env = self.env
        env.restore_state(root_state)
        self._determinize(env)
        try:
            _, r, term, trunc, _, _ = env.step(root.actions[a_idx])
        except be.IllegalActionError:
            root.N[a_idx] += 1.0
            return
        if term or trunc:
            g = r
        else:
            child = root.children[a_idx] or _Node()
            root.children[a_idx] = child
            g = r + self.gamma * self._descend(child, env)
        root.N[a_idx] += 1.0
        root.W[a_idx] += g

    # -- coroutine variants (docs/BATCHED_MCTS.md §2): identical logic to
    #    _descend/_simulate/run, but they YIELD (obs, mask) at each leaf and
    #    receive (arr, value) from a batched driver, and take an explicit
    #    per-game `env` (so many searches run concurrently). Single-stream path
    #    above is untouched.
    def _descend_gen(self, node, env):
        if not node.expanded:
            obs, mask = self.evaluator.build_input(env)
            arr, value = yield (obs, mask)
            node.expand(*self.evaluator.finish(env, obs, arr, value))
            self.n_leaf_evals += 1
            return value
        a = self._interior_select(node)
        try:
            _, r, term, trunc, _, _ = env.step(node.actions[a])
        except be.IllegalActionError:
            return node.value
        if term or trunc:
            g = r
        else:
            child = node.children[a] or _Node()
            node.children[a] = child
            g = r + self.gamma * (yield from self._descend_gen(child, env))
        node.N[a] += 1.0
        node.W[a] += g
        return g

    def _simulate_gen(self, root, root_state, a_idx, env):
        env.restore_state(root_state)
        self._determinize(env)
        try:
            _, r, term, trunc, _, _ = env.step(root.actions[a_idx])
        except be.IllegalActionError:
            root.N[a_idx] += 1.0
            return
        if term or trunc:
            g = r
        else:
            child = root.children[a_idx] or _Node()
            root.children[a_idx] = child
            g = r + self.gamma * (yield from self._descend_gen(child, env))
        root.N[a_idx] += 1.0
        root.W[a_idx] += g

    def run_gen(self, root_state, env):
        """Coroutine form of `run`: yields (obs, mask) leaf requests, expects
        (arr, value) sent back; returns (chosen_action, decision, value)."""
        root = _Node()
        env.restore_state(root_state)
        obs0, mask0 = self.evaluator.build_input(env)
        arr0, value = yield (obs0, mask0)
        actions, structs, logits, value = self.evaluator.finish(env, obs0, arr0, value)
        root.expand(actions, structs, logits, value)
        self.n_leaf_evals += 1
        m = len(actions)
        if m == 1:
            return actions[0], None, value
        g = self.rng.gumbel(size=m)
        survivors = list(range(m))
        n_phases = max(1, math.ceil(math.log2(m)))
        for _phase in range(n_phases):
            per = max(1, self.n_sim // (n_phases * len(survivors)))
            for a in survivors:
                for _ in range(per):
                    yield from self._simulate_gen(root, root_state, a, env)
            q = self._completed_q(root)
            sig = self._sigma(root, q)
            scores = {a: g[a] + root.logits[a] + sig[a] for a in survivors}
            keep = max(1, len(survivors) // 2)
            survivors = sorted(survivors, key=lambda a: -scores[a])[:keep]
        q = self._completed_q(root)
        sig = self._sigma(root, q)
        final = g + root.logits + sig
        chosen = max(survivors, key=lambda a: final[a])
        if self.target_temp <= 0.0:
            pi = np.zeros(m, dtype=np.float64)
            pi[chosen] = 1.0
        else:
            pi = _softmax((root.logits + sig) / self.target_temp)
        obs, masks = self._obs_snapshot(root_state)
        decision = Decision(obs, masks, structs, pi)
        return actions[chosen], decision, value

    # -- public search -----------------------------------------------------
    def run(self, root_state):
        """Search from `root_state` (a BalatroState). Returns
        (chosen_action_dict, decision_or_None, root_value)."""
        env = self.env
        root = _Node()
        # Root prior = the agent's ACTUAL policy on its REAL observation — no
        # determinization here (that would make the current decision's prior
        # depend on a hypothetical world). Worlds are sampled per simulation,
        # inside the descent, so future draws/hidden cards are what get
        # resampled — not the decision the agent is presently making.
        env.restore_state(root_state)
        actions, structs, logits, value = self.evaluator.expand(env)
        root.expand(actions, structs, logits, value)
        self.n_leaf_evals += 1
        m = len(actions)
        if m == 1:
            return actions[0], None, value

        g = self.rng.gumbel(size=m)
        survivors = list(range(m))
        n_phases = max(1, math.ceil(math.log2(m)))
        for _phase in range(n_phases):
            per = max(1, self.n_sim // (n_phases * len(survivors)))
            for a in survivors:
                for _ in range(per):
                    self._simulate(root, root_state, a)
            q = self._completed_q(root)
            sig = self._sigma(root, q)
            scores = {a: g[a] + root.logits[a] + sig[a] for a in survivors}
            keep = max(1, len(survivors) // 2)
            survivors = sorted(survivors, key=lambda a: -scores[a])[:keep]

        q = self._completed_q(root)
        sig = self._sigma(root, q)
        final = g + root.logits + sig
        chosen = max(survivors, key=lambda a: final[a])

        # Policy-improvement target. Default (target_temp=1.0) is the sound soft
        # Gumbel target: softmax over candidates of logits + σ(completedQ). A low
        # temperature sharpens it; target_temp<=0 emits a hard one-hot on the
        # chosen action (strongest distillation signal — see __init__).
        if self.target_temp <= 0.0:
            pi = np.zeros(m, dtype=np.float64)
            pi[chosen] = 1.0
        else:
            pi = _softmax((root.logits + sig) / self.target_temp)
        obs, masks = self._obs_snapshot(root_state)
        decision = Decision(obs, masks, structs, pi)
        return actions[chosen], decision, value

    def _obs_snapshot(self, root_state):
        """Obs/masks the AGENT actually sees at the root (NO determinization) —
        the training input. Face-down identities stay folded/hidden, so the
        recorded features match exactly what the deployed agent observes."""
        env = self.env
        env.restore_state(root_state)
        obs = {k: np.asarray(v).copy() for k, v in env.obs().items()}
        masks = {k: np.asarray(v).copy() for k, v in env.masks().items()}
        return obs, masks
