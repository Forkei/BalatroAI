"""Minimal Gymnasium wrapper over balatro_env for SB3-style smoke tests.

The flat Discrete action space has a STATIC layout (ENV_SPEC.md
non-negotiable #1): fixed blocks, never re-enumerated. Index i means the
same action every step; illegal entries are masked via `action_masks()`
(sb3-contrib MaskablePPO convention).

Flat layout (1320 actions; the first 482 are the original layout, unchanged):
    [0]        select_blind
    [1]        skip_blind
    [2..220)   play subset k    (218 static <=5-of-8 subsets over hand slots 0..7)
    [220..438) discard subset k
    [438..448) sell_joker i     (10)
    [448..452) sell_consumable i (4)
    [452..456) use_consumable i  (4, canonical targets)
    [456..465) buy shop row i    (9: 6 cards, voucher, 2 pack rows unused)
    [465..471) buy_and_use row i (6)
    [471]      reroll
    [472..474) open_pack i       (2)
    [474..479) pick_pack_card i  (5, canonical targets)
    [479]      skip_pack
    [480]      cash_out
    [481]      end_shop
    [482..901)  play subset k   (the 419 rows naming hand slots 8 / 9 of the
                10-slot hand window: rows 218.. of the nested table)
    [901..1320) discard subset k (same 419 rows)

move_joker and rearrange_hand are intentionally not in the flat layout
(compat wrapper is for smoke tests only; the factored interface has them).
Targeted consumable/pack picks use the first VALID target set from
env.legal_actions() — canonical, deterministic, still a fixed flat slot.
"""

from __future__ import annotations

import itertools

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import balatro_env as be

SPEC = be.env_spec()

# The nested static subset table over the hand WINDOW (policy.SUBSETS, engine
# preview::SUBSETS): the original 218 <=5-of-8 rows first (sizes 1..5,
# lexicographic), then the rows containing slot 8, then those containing slot 9
# (637 rows for the 10-slot window). Indices are window slots; `"slots": "window"`
# tells the env so (see engine-py/README.md "The hand window").
HAND_WINDOW = SPEC["HAND_WINDOW"]
BASE_WINDOW = SPEC["BASE_WINDOW"]
SUBSETS: list[tuple[int, ...]] = []
for _size in range(1, 6):
    SUBSETS.extend(itertools.combinations(range(BASE_WINDOW), _size))
for _w in range(BASE_WINDOW + 1, HAND_WINDOW + 1):
    for _size in range(1, 6):
        SUBSETS.extend(c for c in itertools.combinations(range(_w), _size) if c[-1] == _w - 1)
assert len(SUBSETS) == SPEC["N_SUB"] and SUBSETS == list(map(tuple, be.subsets_table()))

# Vectorized subset tables: SUB_MATRIX[k, c] == (c in SUBSETS[k]).
SUB_MATRIX = np.zeros((len(SUBSETS), HAND_WINDOW), dtype=bool)
for _k, _sub in enumerate(SUBSETS):
    SUB_MATRIX[_k, list(_sub)] = True
SUB_SIZES = SUB_MATRIX.sum(axis=1)

N_PLAY = SPEC["N_SUB_BASE"]          # the original 218 rows (flat layout v1)
N_EXT = len(SUBSETS) - N_PLAY        # 419 window rows, appended at the end
OFF_SELECT = 0
OFF_SKIP = 1
OFF_PLAY = 2
OFF_DISCARD = OFF_PLAY + N_PLAY  # 220
OFF_SELL_JOKER = OFF_DISCARD + N_PLAY  # 438
OFF_SELL_CONS = OFF_SELL_JOKER + SPEC["MAX_JOKERS"]  # 448
OFF_USE_CONS = OFF_SELL_CONS + SPEC["MAX_CONS"]  # 452
OFF_BUY = OFF_USE_CONS + SPEC["MAX_CONS"]  # 456
OFF_BUY_USE = OFF_BUY + SPEC["N_SHOP"]  # 465
OFF_REROLL = OFF_BUY_USE + SPEC["MAX_SHOP_CARDS"]  # 471
OFF_OPEN_PACK = OFF_REROLL + 1  # 472
OFF_PICK_PACK = OFF_OPEN_PACK + SPEC["N_PACKS"]  # 474
OFF_SKIP_PACK = OFF_PICK_PACK + SPEC["MAX_PACK"]  # 479
OFF_CASH_OUT = OFF_SKIP_PACK + 1  # 480
OFF_END_SHOP = OFF_CASH_OUT + 1  # 481
N_FLAT_V1 = OFF_END_SHOP + 1  # 482: the original layout, indices unchanged
OFF_PLAY_EXT = N_FLAT_V1  # 482: play rows 218.. of the nested table
OFF_DISCARD_EXT = OFF_PLAY_EXT + N_EXT  # 901
N_FLAT = OFF_DISCARD_EXT + N_EXT  # 1320


def _box(shape, dtype=np.float32):
    return spaces.Box(-np.inf, np.inf, shape=shape, dtype=dtype)


class BalatroGymEnv(gym.Env):
    """Dict observation space + static flat Discrete action space."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        super().__init__()
        self._env = be.BalatroEnv(config)
        s = SPEC
        cat = s["CATALOG_SIZE"]
        self.observation_space = spaces.Dict(
            {
                "hand": _box((s["MAX_HAND"], s["F_CARD"])),
                "jokers_id": spaces.Box(0, cat, (s["MAX_JOKERS"],), np.int64),
                "jokers": _box((s["MAX_JOKERS"], s["F_JOKER"])),
                "consumables_id": spaces.Box(0, cat, (s["MAX_CONS"],), np.int64),
                "consumables": _box((s["MAX_CONS"], s["F_CONS"])),
                "shop_id": spaces.Box(0, cat, (s["N_SHOP"],), np.int64),
                "shop": _box((s["N_SHOP"], s["F_SHOP"])),
                "pack_id": spaces.Box(0, cat, (s["MAX_PACK"],), np.int64),
                "pack": _box((s["MAX_PACK"], s["F_CARD"])),
                "deck_remaining": _box((s["DECK_REMAINING"],)),
                "deck_aux": _box((s["DECK_AUX"],)),
                "deck_mods": _box((s["MAX_DECK_MODS"], s["F_CARD"])),
                "global": _box((s["GLOBAL_LEN"],)),
                "global_ids": spaces.Box(
                    0, max(cat, 64), (s["GLOBAL_IDS_LEN"],), np.int64
                ),
            }
        )
        self.action_space = spaces.Discrete(N_FLAT)
        self._mask: dict | None = None

    # -- gym API ---------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        # gymnasium's base reset only accepts int seeds; balatro_env also
        # takes 8-char string seeds (e.g. eval seed sets) — pass those only
        # to the engine.
        super().reset(seed=seed if isinstance(seed, int) else None)
        obs, mask, info = self._env.reset(seed)
        self._mask = mask
        return obs, info

    def step(self, action: int):
        d = self._decode(int(action))
        obs, reward, terminated, truncated, mask, info = self._env.step(d)
        self._mask = mask
        return obs, reward, terminated, truncated, info

    # -- masking (sb3-contrib MaskablePPO convention) ---------------------

    def action_masks(self) -> np.ndarray:
        m = self._mask
        flat = np.zeros(N_FLAT, dtype=bool)
        if m is None:
            return flat
        atm = m["action_type_mask"]
        flat[OFF_SELECT] = atm[0]
        flat[OFF_SKIP] = atm[1]
        cardw = np.asarray(m["card_mask"], dtype=bool)[:HAND_WINDOW]
        forced = np.flatnonzero(m["card_forced_mask"])
        # Vectorized over the static subsets of the hand window. A Cerulean Bell
        # card outside the window is already swapped into slot 9 by the env's
        # window view, so `forced` is always inside the window here.
        card_ok = ~(SUB_MATRIX & ~cardw).any(axis=1)
        if forced.size:
            if (forced >= HAND_WINDOW).any():
                forced_ok = np.zeros(len(SUBSETS), dtype=bool)
            else:
                forced_ok = SUB_MATRIX[:, forced].all(axis=1)
            card_ok &= forced_ok
        for row, (base, base_ext, on) in enumerate(
            ((OFF_PLAY, OFF_PLAY_EXT, atm[2]), (OFF_DISCARD, OFF_DISCARD_EXT, atm[3]))
        ):
            if not on:
                continue
            lo, hi = m["select_bounds"][row]
            ok = card_ok & (SUB_SIZES >= lo) & (SUB_SIZES <= hi)
            flat[base : base + N_PLAY] = ok[:N_PLAY]
            flat[base_ext : base_ext + N_EXT] = ok[N_PLAY:]
        for i in range(SPEC["MAX_JOKERS"]):
            flat[OFF_SELL_JOKER + i] = m["joker_mask"][i]
        for i in range(SPEC["MAX_CONS"]):
            flat[OFF_SELL_CONS + i] = m["consumable_sell_mask"][i]
            flat[OFF_USE_CONS + i] = m["consumable_use_mask"][i]
        for i in range(SPEC["N_SHOP"]):
            flat[OFF_BUY + i] = m["shop_mask"][i]
        for i in range(SPEC["MAX_SHOP_CARDS"]):
            flat[OFF_BUY_USE + i] = m["shop_buy_and_use_mask"][i]
        flat[OFF_REROLL] = atm[10]
        for i in range(SPEC["N_PACKS"]):
            flat[OFF_OPEN_PACK + i] = m["pack_open_mask"][i]
        for i in range(SPEC["MAX_PACK"]):
            flat[OFF_PICK_PACK + i] = m["pack_mask"][i]
        flat[OFF_SKIP_PACK] = atm[13]
        flat[OFF_CASH_OUT] = atm[14]
        flat[OFF_END_SHOP] = atm[15]
        return flat

    # -- decoding ---------------------------------------------------------

    def _canonical_targets(self, action_type: int, index: int) -> list[int]:
        """First valid target set from the factored legal-action list."""
        for a in self._env.legal_actions():
            if a["type"] == action_type and a.get("index") == index:
                return list(a.get("targets", []))
        return []

    def _decode(self, a: int) -> dict:
        if a == OFF_SELECT:
            return {"type": 0}
        if a == OFF_SKIP:
            return {"type": 1}
        if OFF_PLAY <= a < OFF_DISCARD:
            return {"type": 2, "cards": list(SUBSETS[a - OFF_PLAY]), "slots": "window"}
        if OFF_DISCARD <= a < OFF_SELL_JOKER:
            return {"type": 3, "cards": list(SUBSETS[a - OFF_DISCARD]), "slots": "window"}
        if OFF_PLAY_EXT <= a < OFF_DISCARD_EXT:
            return {"type": 2, "cards": list(SUBSETS[N_PLAY + a - OFF_PLAY_EXT]), "slots": "window"}
        if OFF_DISCARD_EXT <= a < N_FLAT:
            return {"type": 3, "cards": list(SUBSETS[N_PLAY + a - OFF_DISCARD_EXT]), "slots": "window"}
        if OFF_SELL_JOKER <= a < OFF_SELL_CONS:
            return {"type": 4, "index": a - OFF_SELL_JOKER}
        if OFF_SELL_CONS <= a < OFF_USE_CONS:
            return {"type": 5, "index": a - OFF_SELL_CONS}
        if OFF_USE_CONS <= a < OFF_BUY:
            i = a - OFF_USE_CONS
            return {"type": 6, "index": i, "targets": self._canonical_targets(6, i)}
        if OFF_BUY <= a < OFF_BUY_USE:
            return {"type": 8, "index": a - OFF_BUY}
        if OFF_BUY_USE <= a < OFF_REROLL:
            return {"type": 9, "index": a - OFF_BUY_USE}
        if a == OFF_REROLL:
            return {"type": 10}
        if OFF_OPEN_PACK <= a < OFF_PICK_PACK:
            return {"type": 11, "index": a - OFF_OPEN_PACK}
        if OFF_PICK_PACK <= a < OFF_SKIP_PACK:
            i = a - OFF_PICK_PACK
            return {"type": 12, "index": i, "targets": self._canonical_targets(12, i)}
        if a == OFF_SKIP_PACK:
            return {"type": 13}
        if a == OFF_CASH_OUT:
            return {"type": 14}
        if a == OFF_END_SHOP:
            return {"type": 15}
        raise ValueError(f"flat action {a} out of range (N_FLAT={N_FLAT})")


if __name__ == "__main__":
    # Tiny self-check: random masked rollout through the flat interface.
    import random

    env = BalatroGymEnv()
    rng = random.Random(0)
    for ep in range(5):
        obs, info = env.reset(seed=ep)
        assert env.observation_space.contains(
            {k: np.asarray(v) for k, v in obs.items()}
        ), "obs must be inside the declared space"
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            mask = env.action_masks()
            legal = np.flatnonzero(mask)
            assert legal.size > 0, "flat mask must have a legal action"
            obs, r, terminated, truncated, info = env.step(rng.choice(legal))
            steps += 1
        print(f"episode {ep}: {steps} steps, ante {info['ante']}, won {info['won']}")
    print(f"flat action space OK (N_FLAT={N_FLAT})")
