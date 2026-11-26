"""Exact replay + policy rollout-recording for BalatroAI.

Two entry points:

- ``replay(record) -> Trajectory``: re-drives a fresh ``BalatroEnv`` with the
  record's seed + config, applies the recorded actions, and captures the full
  per-action state (state name, ante, round, chips, blind + required, dollars,
  hand, jokers, shop, and the per-play score breakdown from ``info``). It
  asserts the reconstructed outcome matches the record's stored outcome and
  warns loudly if the current engine commit differs from the record's (a
  replay is only guaranteed exact on the engine that produced the record).

- ``rollout_and_record(policy, seeds, greedy=True) -> list[GameRecord]``: plays
  the trained net on the given seeds and records as it goes. Because the
  records are generated on the CURRENT engine, replaying them is guaranteed
  consistent.

Both use the engine's factored obs/mask/info dicts (docs/ENV_SPEC.md).
Card/joker/shop identities are decoded to human-readable keys via the catalog.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# balatro_env and policy.py live in engine-py/python.
_ENGINE_PY = Path(__file__).resolve().parent.parent / "engine-py" / "python"
if str(_ENGINE_PY) not in sys.path:
    sys.path.insert(0, str(_ENGINE_PY))

import balatro_env as be  # noqa: E402

from recorder import GameRecord, engine_commit  # noqa: E402

# --------------------------------------------------------------------------
# Static tables from the engine (catalog / feature columns / blind names).
# --------------------------------------------------------------------------

SPEC = be.env_spec()
CATALOG_KEYS = be.catalog_keys()      # index == catalog id ("" at 0)
CATALOG_NAMES = be.catalog_names()    # display names, same indexing

# Card feature columns (engine-py/src/spec.rs).
C_RANK, C_SUIT = 0, 13                 # one-hot 13 (rank id 2..14), one-hot 4
C_ENH, C_ED, C_SEAL, C_PRESENT = 17, 18, 19, 20
_RANK_STR = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
_SUIT_STR = ["s", "h", "c", "d"]       # Spades, Hearts, Clubs, Diamonds

# Action type ids (policy.py / ENV_SPEC).
A_PLAY, A_DISCARD, A_BUY, A_BUY_USE = 2, 3, 8, 9

# Friendly blind names (keys from be.blind_keys()); bosses read nicer in charts.
BLIND_NAMES = {
    "bl_small": "Small Blind", "bl_big": "Big Blind",
    "bl_hook": "The Hook", "bl_ox": "The Ox", "bl_house": "The House",
    "bl_wall": "The Wall", "bl_wheel": "The Wheel", "bl_arm": "The Arm",
    "bl_club": "The Club", "bl_fish": "The Fish", "bl_psychic": "The Psychic",
    "bl_goad": "The Goad", "bl_water": "The Water", "bl_window": "The Window",
    "bl_manacle": "The Manacle", "bl_eye": "The Eye", "bl_mouth": "The Mouth",
    "bl_plant": "The Plant", "bl_serpent": "The Serpent",
    "bl_pillar": "The Pillar", "bl_needle": "The Needle", "bl_head": "The Head",
    "bl_tooth": "The Tooth", "bl_flint": "The Flint", "bl_mark": "The Mark",
    "bl_final_acorn": "Amber Acorn", "bl_final_leaf": "Verdant Leaf",
    "bl_final_vessel": "Violet Vessel", "bl_final_heart": "Crimson Heart",
    "bl_final_bell": "Cerulean Bell",
}
_NON_BOSS = {"bl_small", "bl_big"}


def blind_display(key: str | None) -> str:
    if not key:
        return "None"
    return BLIND_NAMES.get(key, key)


def is_boss_blind(key: str | None) -> bool:
    return bool(key) and key not in _NON_BOSS


def catalog_key(cid: int) -> str:
    return CATALOG_KEYS[cid] if 0 <= cid < len(CATALOG_KEYS) else str(cid)


def _ids_to_keys(id_arr: np.ndarray) -> list[str]:
    return [catalog_key(int(c)) for c in np.asarray(id_arr) if int(c) != 0]


def decode_hand(hand: np.ndarray) -> list[str]:
    """Present hand cards as short strings, e.g. ``["As", "Th", "2c"]``."""
    hand = np.asarray(hand)
    out: list[str] = []
    for row in hand:
        if row[C_PRESENT] <= 0.5:
            continue
        rank_id = int(np.argmax(row[C_RANK:C_RANK + 13])) + 2   # 2..14
        suit_id = int(np.argmax(row[C_SUIT:C_SUIT + 4]))
        rank = _RANK_STR.get(rank_id, str(rank_id))
        out.append(f"{rank}{_SUIT_STR[suit_id]}")
    return out


# --------------------------------------------------------------------------
# Trajectory: one frame per applied action (+ the reset frame at index 0).
# --------------------------------------------------------------------------

@dataclass
class Frame:
    idx: int                       # action index (0 = post-reset, pre-action)
    action: dict[str, Any] | None  # the action applied to REACH the next frame
    state: str
    ante: int
    round: int
    chips: float                   # round score so far (resets each blind)
    blind: str | None              # blind key
    blind_name: str
    blind_required: float | None   # chips needed to clear
    is_boss: bool
    dollars: int
    hands_left: int
    discards_left: int
    hand: list[str]
    jokers: list[str]
    shop: list[str]
    reward: float = 0.0
    blind_cleared: bool = False
    last_play: dict[str, Any] | None = None   # per-play score breakdown


@dataclass
class Trajectory:
    record: GameRecord
    frames: list[Frame]
    engine_commit_now: str
    outcome_matches: bool
    outcome_diff: dict[str, Any] = field(default_factory=dict)

    # convenience series for charts -----------------------------------------
    @property
    def score_series(self) -> list[float]:
        return [f.chips for f in self.frames]

    @property
    def dollars_series(self) -> list[int]:
        return [f.dollars for f in self.frames]

    def joker_buy_indices(self) -> list[int]:
        """Frame indices where the joker count increased (a joker entered)."""
        out, prev = [], 0
        for f in self.frames:
            n = len(f.jokers)
            if n > prev:
                out.append(f.idx)
            prev = n
        return out

    def blind_clear_indices(self) -> list[int]:
        return [f.idx for f in self.frames if f.blind_cleared]

    def boss_frame_indices(self) -> list[int]:
        return [f.idx for f in self.frames if f.is_boss]


def _make_frame(idx, action, obs, info, reward=0.0) -> Frame:
    blind = info.get("blind")
    return Frame(
        idx=idx, action=action, state=info["state"], ante=info["ante"],
        round=info["round"], chips=float(info["chips"]), blind=blind,
        blind_name=blind_display(blind),
        blind_required=(None if info.get("blind_chips") is None
                        else float(info["blind_chips"])),
        is_boss=is_boss_blind(blind), dollars=int(info["dollars"]),
        hands_left=int(info["hands_left"]),
        discards_left=int(info["discards_left"]),
        hand=decode_hand(obs["hand"]), jokers=_ids_to_keys(obs["jokers_id"]),
        shop=_ids_to_keys(obs["shop_id"]), reward=float(reward),
        blind_cleared=bool(info.get("blind_cleared", False)),
        last_play=info.get("last_play"),
    )


def _env_config(record: GameRecord) -> dict[str, Any]:
    """BalatroEnv runtime config. deck/stake/unlock are engine-fixed metadata
    (Red / White / fresh); the engine env only takes endless / max_steps."""
    return {"endless": False, "max_steps": 20_000}


def replay(record: GameRecord, strict: bool = True) -> Trajectory:
    """Reconstruct every per-action state for a record. See module docstring.

    ``strict`` (default True) asserts the reconstructed outcome matches the
    stored one -- but only when engine commits agree; on a commit mismatch the
    assertion is downgraded to a warning (divergence is expected).
    """
    now = engine_commit()
    commit_ok = (record.engine_commit == now)
    if not commit_ok:
        warnings.warn(
            "ENGINE COMMIT MISMATCH: record was made on "
            f"{record.engine_commit!r} but the current engine is {now!r}. "
            "Replay may diverge -- outcome assertions are downgraded to "
            "warnings.", stacklevel=2)

    env = be.BalatroEnv(_env_config(record))
    obs, _mask, info = env.reset(seed=record.seed)
    frames = [_make_frame(0, None, obs, info)]

    for i, action in enumerate(record.actions, start=1):
        obs, reward, term, trunc, _mask, info = env.step(action)
        frames.append(_make_frame(i, action, obs, info, reward))
        if term or trunc:
            break

    # -- verify outcome ----------------------------------------------------
    last = info
    got = {
        "won": bool(last["won"]),
        "final_ante": int(last["ante"]),
        "final_round": int(last["round"]),
        "final_dollars": int(last["dollars"]),
    }
    want = {
        "won": record.won, "final_ante": record.final_ante,
        "final_round": record.final_round,
        "final_dollars": record.final_dollars,
    }
    diff = {k: {"record": want[k], "replay": got[k]}
            for k in want if want[k] != got[k]}
    matches = not diff
    if diff:
        msg = f"replay outcome mismatch for seed {record.seed}: {diff}"
        if strict and commit_ok:
            raise AssertionError(msg)
        warnings.warn(msg, stacklevel=2)

    return Trajectory(record=record, frames=frames, engine_commit_now=now,
                      outcome_matches=matches, outcome_diff=diff)


# --------------------------------------------------------------------------
# Policy rollout -> GameRecord (records generated on the CURRENT engine).
# --------------------------------------------------------------------------

# obs/mask dtype contracts (mirror train_v2.py; kept local so analysis/ is
# self-contained).
OBS_SPECS = {
    "hand": "float32", "jokers_id": "int64", "jokers": "float32",
    "consumables_id": "int64", "consumables": "float32",
    "shop_id": "int64", "shop": "float32", "pack_id": "int64",
    "pack": "float32", "deck_remaining": "float32", "deck_aux": "float32",
    "global": "float32", "global_ids": "int64",
}
MASK_SPECS = {
    "action_type_mask": "bool", "card_mask": "bool", "card_forced_mask": "bool",
    "joker_mask": "bool", "consumable_sell_mask": "bool",
    "consumable_use_mask": "bool", "shop_mask": "bool",
    "shop_buy_and_use_mask": "bool", "pack_open_mask": "bool",
    "pack_mask": "bool", "select_bounds": "int64", "use_target_bounds": "int64",
}


def load_policy(ckpt_path: Path | str, device: str = "cpu"):
    """Load a train_v2 checkpoint into a BalatroPolicy (eval mode).

    Rebuilds the net from the architecture hyperparams stored in the
    checkpoint's ``config`` (falling back to policy.py defaults).
    """
    import torch
    from policy import BalatroPolicy

    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    kw = {k: cfg[k] for k in ("d_model", "n_layers", "n_heads", "d_ff",
                              "d_trunk") if k in cfg}
    pol = BalatroPolicy(**kw).to(device)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    pol.load_state_dict(state)
    pol.eval()
    return pol


def _stack(batch_dicts: list[dict], specs: dict, device):
    import torch
    out = {}
    for k, dt in specs.items():
        arr = np.stack([np.asarray(b[k]) for b in batch_dicts])
        out[k] = torch.as_tensor(arr).to(device=device, dtype=getattr(torch, dt))
    return out


class _GameBuilder:
    """Accumulates one game's actions + outcome-summary state."""

    __slots__ = ("seed", "actions", "blinds_beaten", "hand_type_counts",
                 "last_info", "last_obs", "final_score")

    def __init__(self, seed: str, obs: dict, info: dict):
        self.seed = seed
        self.actions: list[dict] = []
        self.blinds_beaten = 0
        self.hand_type_counts: dict[str, int] = {}
        self.last_info = info
        self.last_obs = obs
        self.final_score = float(info.get("chips", 0.0))

    def record_step(self, action: dict, obs: dict, info: dict) -> None:
        self.actions.append(action)
        self.last_info, self.last_obs = info, obs
        self.final_score = float(info.get("chips", self.final_score))
        if info.get("blind_cleared"):
            self.blinds_beaten += 1
        lp = info.get("last_play")
        if lp and lp.get("hand"):
            h = lp["hand"]
            self.hand_type_counts[h] = self.hand_type_counts.get(h, 0) + 1

    def finish(self, config: dict) -> GameRecord:
        info, obs = self.last_info, self.last_obs
        won = bool(info.get("won", False))
        blind = info.get("blind")
        death = "win" if won else blind_display(blind)
        jokers = _ids_to_keys(obs["jokers_id"])
        return GameRecord(
            seed=self.seed, config=config, actions=self.actions, won=won,
            final_ante=int(info.get("ante", 0)),
            final_round=int(info.get("round", 0)),
            final_score=self.final_score,
            final_dollars=int(info.get("dollars", 0)),
            blinds_beaten=self.blinds_beaten, death_cause=death,
            n_jokers=len(jokers), joker_keys_final=jokers,
            hand_type_counts=self.hand_type_counts,
        )


def rollout_and_record(
    policy,
    seeds: list,
    greedy: bool = True,
    device: str = "cpu",
    batch_size: int = 64,
    config: dict | None = None,
    progress: bool = True,
) -> list[GameRecord]:
    """Greedily (or stochastically) play the net on ``seeds`` and record each.

    Runs a fixed pool of ``batch_size`` independent ``BalatroEnv`` instances in
    lockstep so policy inference is batched (the expensive part) while every
    game keeps full seed control -- no vec auto-reset ambiguity. Records are
    produced on the current engine, so ``replay()`` reproduces them exactly.
    """
    import torch
    from policy import actions_to_dicts

    cfg_meta = config or {"deck": "red", "stake": "white", "unlock": "fresh"}
    env_cfg = {"endless": False, "max_steps": 20_000}
    seeds = [str(s) for s in seeds]
    queue = list(seeds)
    n_pool = min(batch_size, len(queue))
    records: list[GameRecord] = []

    envs = [be.BalatroEnv(env_cfg) for _ in range(n_pool)]
    builders: list[_GameBuilder | None] = [None] * n_pool
    obs_list: list[dict | None] = [None] * n_pool
    mask_list: list[dict | None] = [None] * n_pool

    def _assign(slot: int) -> bool:
        if not queue:
            return False
        s = queue.pop()
        obs, mask, info = envs[slot].reset(seed=s)
        builders[slot] = _GameBuilder(info["seed"], obs, info)
        obs_list[slot], mask_list[slot] = obs, mask
        return True

    active = [i for i in range(n_pool) if _assign(i)]

    while active:
        obs_batch = [obs_list[i] for i in active]
        mask_batch = [mask_list[i] for i in active]
        obs_t = _stack(obs_batch, OBS_SPECS, device)
        mask_t = _stack(mask_batch, MASK_SPECS, device)
        with torch.no_grad():
            out = policy.act(obs_t, mask_t, greedy=greedy)
        dicts = actions_to_dicts(
            out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
            out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
            out["a_ntgt"].cpu().numpy(),
            np.stack([np.asarray(o["consumables_id"]) for o in obs_batch]),
            np.stack([np.asarray(o["pack_id"]) for o in obs_batch]))

        finished_slots: list[int] = []
        for bi, slot in enumerate(active):
            a = dicts[bi]
            if a is None:                       # fallback: no modelled action
                legal = envs[slot].legal_actions()
                a = legal[0]
            obs, reward, term, trunc, mask, info = envs[slot].step(a)
            builders[slot].record_step(a, obs, info)
            obs_list[slot], mask_list[slot] = obs, mask
            if term or trunc:
                records.append(builders[slot].finish(cfg_meta))
                if progress and len(records) % 50 == 0:
                    print(f"  recorded {len(records)}/{len(seeds)} games",
                          flush=True)
                if not _assign(slot):
                    finished_slots.append(slot)

        if finished_slots:
            fs = set(finished_slots)
            active = [i for i in active if i not in fs]

    if progress:
        print(f"  recorded {len(records)}/{len(seeds)} games (done)",
              flush=True)
    return records
