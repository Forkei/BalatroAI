"""Shared plumbing for the MCTS self-play stack.

The Rust/Python boundary (see docs/MCTS.md):

* **Rust (`balatro_env`, the engine)** owns everything correctness- and
  speed-critical: the true game state, cheap `clone_state`/`restore_state`,
  the factored legal-action enumeration + masks, the observation tensors, and
  — the piece this whole build turns on — `determinize(seed)`, the
  information-set resampling that makes the search fair.
* **Python (this package)** owns the tree: Gumbel-AlphaZero selection,
  per-simulation determinization calls, batched neural-net leaf evaluation
  (the 4.55M entity-token transformer in `engine-py/python/policy.py`, reused
  verbatim for priors + value), and the self-play/training loop.

The net runs in Python/torch, and both obs building and legal-move
enumeration already live behind PyO3, so a Python-driven search that calls the
Rust primitives is the cleanest robust boundary. The hot path (leaf eval) is
batched across the many parallel self-play games on the GPU run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Reuse the policy module shipped with engine-py.
_PYDIR = Path(__file__).resolve().parent.parent / "engine-py" / "python"
if str(_PYDIR) not in sys.path:
    sys.path.insert(0, str(_PYDIR))

import balatro_env as be  # noqa: E402
from policy import (  # noqa: E402,F401
    BalatroPolicy, actions_to_dicts, MAX_TGT,
)

OBS_SPECS = {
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
    return {k: torch.as_tensor(np.asarray(batch[k])).to(device=device, dtype=dt)
            for k, dt in specs.items()}


def stack_np(single: dict, reps: int) -> dict:
    """Tile a single-env obs/mask dict (each value already shaped like one
    env's array) into a batch of `reps` identical rows."""
    return {k: np.repeat(np.asarray(v)[None, ...], reps, axis=0)
            for k, v in single.items()}


def batch_np(singles: list) -> dict:
    """Stack a list of single-env dicts into one batched dict."""
    keys = singles[0].keys()
    return {k: np.stack([np.asarray(s[k]) for s in singles], axis=0) for k in keys}


def load_policy(ckpt_path: str | None, device: torch.device) -> BalatroPolicy:
    """Build the policy and (optionally) warm-start from a PPO checkpoint.

    Reads the net dims from the checkpoint's saved ``config`` so a checkpoint
    trained with non-default d_model/heads (e.g. run 3's d_model=256) loads
    correctly; falls back to the run-2 defaults when absent.
    """
    ck = None
    cfg = {}
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ck.get("config", {}) or {}
    arch = dict(d_model=cfg.get("d_model", 192), n_layers=cfg.get("n_layers", 4),
                n_heads=cfg.get("n_heads", 6), d_ff=cfg.get("d_ff", 768),
                d_trunk=cfg.get("d_trunk", 1024))
    if ck is not None:
        # prefer an explicit saved arch, else infer from the weight SHAPES
        # (authoritative -- some checkpoints carry a stale/absent config).
        arch.update({k: v for k, v in (ck.get("arch") or {}).items() if v is not None})
        sd = ck["model"]
        try:
            arch["d_model"] = sd["out_norm.bias"].shape[0]
            arch["d_ff"] = sd["encoder.layers.0.linear1.weight"].shape[0]
            arch["d_trunk"] = sd["trunk.0.weight"].shape[0]
            arch["n_layers"] = len([k for k in sd if k.endswith(".self_attn.in_proj_weight")])
            if arch["d_model"] % arch["n_heads"] != 0:
                arch["n_heads"] = 8
        except KeyError:
            pass
    pol = BalatroPolicy(**arch).to(device)
    if ck is not None:
        pol.load_state_dict(ck["model"])
    pol.eval()
    return pol


def action_key(d: dict) -> tuple:
    """Canonical, hashable identity of an action dict for de-duplication."""
    t = int(d["type"])
    if "cards" in d:
        return (t, tuple(sorted(int(x) for x in d["cards"])))
    if "targets" in d:
        return (t, int(d.get("index", -1)), tuple(int(x) for x in d["targets"]))
    if "to" in d:  # move_joker: from -> to
        return (t, int(d.get("index", -1)), int(d["to"]))
    if "index" in d:
        return (t, int(d["index"]))
    return (t,)
