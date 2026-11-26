"""Shared helpers of the hand-window reference test (D2).

The reference file `handwindow_ref_v4a.npz` was recorded from the PRE-CHANGE
build (218-row subset table, window of 8 slots, strict face-down rule) by
`record_ref.py`; `tests/test_handwindow_equiv.py` replays it against the
current build. Both import this module so the digests are computed the same way.

Per (step, env) the recorder stores one 8-byte blake2b digest per observation /
mask field. `sub_play` is digested over its FIRST 218 rows only (the rows the old
build had); the new build's extra rows are checked to be zero separately.
"""

from __future__ import annotations

import hashlib

import numpy as np

BASE_ROWS = 218          # rows of sub_play the pre-change build had
HAND_WINDOW_OLD = 8      # slots the pre-change build addressed

OBS_F_KEYS = ("hand", "jokers", "consumables", "shop", "pack", "pack_effect",
              "deck_remaining", "deck_aux", "deck_mods", "global", "sub_play",
              "g_pv", "shop_x", "pack_x", "jokers_x", "g_x")
OBS_I_KEYS = ("jokers_id", "consumables_id", "shop_id", "pack_id", "global_ids")
MASK_KEYS = ("action_type_mask", "card_mask", "card_forced_mask", "joker_mask",
             "joker_move_mask", "consumable_sell_mask", "consumable_use_mask",
             "shop_mask", "shop_buy_and_use_mask", "pack_open_mask", "pack_mask",
             "select_bounds", "use_target_bounds")
ALL_KEYS = OBS_F_KEYS + OBS_I_KEYS + MASK_KEYS

C_PRESENT, C_FACE_DOWN = 20, 22


def _dig(a: np.ndarray) -> int:
    return int.from_bytes(hashlib.blake2b(a.tobytes(), digest_size=8).digest(), "little")


def field_digests(obs: dict, masks: dict) -> np.ndarray:
    """(N, len(ALL_KEYS)) uint64 digests of one batch (numpy obs / mask dicts)."""
    n = obs["hand"].shape[0]
    out = np.zeros((n, len(ALL_KEYS)), dtype=np.uint64)
    for j, k in enumerate(ALL_KEYS):
        a = obs[k] if k in obs else masks[k]
        a = np.asarray(a)
        if k == "sub_play":
            a = a[:, :BASE_ROWS]
        if k == "action_type_mask":
            # the recorded builds had 17 action types; the 18th (reroll_boss, env revision 5)
            # is always false below revision 5
            assert not a[:, 17:].any()
            a = a[:, :17]
        if k.startswith(("select_bounds", "use_target_bounds")):
            a = a.astype(np.int64)
        a = np.ascontiguousarray(a)
        for i in range(n):
            out[i, j] = _dig(a[i])
    return out


def hand_stats(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """(hand_n, any_face_down) per env from the hand tokens (first 16 slots)."""
    h = np.asarray(obs["hand"])
    present = h[..., C_PRESENT] > 0.5
    return present.sum(-1), (present & (h[..., C_FACE_DOWN] > 0.5)).any(-1)


def old_obs_f_to_new(old: np.ndarray, packed_spec: dict) -> np.ndarray:
    """Lift packed float obs rows recorded by the PRE-CHANGE build (218-row
    `sub_play`) into the current layout: every field is copied to its new
    offset, the extra `sub_play` rows stay zero."""
    fields = packed_spec["obs_f"]
    old = np.atleast_2d(old)
    new = np.zeros((old.shape[0], packed_spec["OBS_F"]), dtype=old.dtype)
    off = 0
    for k in OBS_F_KEYS:
        fs = fields[k]
        n_old = fs["len"] if k != "sub_play" else BASE_ROWS * fs["shape"][-1]
        new[:, fs["offset"]:fs["offset"] + n_old] = old[:, off:off + n_old]
        off += n_old
    assert off == old.shape[1], (off, old.shape)
    return new


def _lift(old: np.ndarray, fields: dict, total: int, new_keys: tuple, shorten: dict | None = None) -> np.ndarray:
    """Copy rows recorded by an older packed layout into the current one: every field the
    old layout had goes to its new offset (`shorten`: field -> its old length), the fields in
    `new_keys` (added since) stay zero."""
    old = np.atleast_2d(old)
    new = np.zeros((old.shape[0], total), dtype=old.dtype)
    off = 0
    for k, fs in fields.items():
        if k in new_keys:
            continue
        n_old = (shorten or {}).get(k, fs["len"])
        new[:, fs["offset"]:fs["offset"] + n_old] = old[:, off:off + n_old]
        off += n_old
    assert off == old.shape[1], (off, old.shape)
    return new


def old_mask_b_to_new(old: np.ndarray, packed_spec: dict) -> np.ndarray:
    """Lift packed bool mask rows recorded by a build with 17 action types and without the
    revision-5 `mask_x5` into the current layout (the new action types and the x5 masks are false;
    the build-goal `play_sub_mask`, added later, is all ones: no goal)."""
    new_keys = ("mask_x5", "play_sub_mask")
    new = _lift(old, packed_spec["mask_b"], packed_spec["MASK_B"], new_keys, {"action_type_mask": 17})
    fs = packed_spec["mask_b"].get("play_sub_mask")
    if fs is not None:
        new[:, fs["offset"]:fs["offset"] + fs["len"]] = 1
    return new


def old_obs_i_to_new(old: np.ndarray, packed_spec: dict) -> np.ndarray:
    """Lift packed id rows recorded before the revision-5 `x5_id` array (zero = no id)."""
    return _lift(old, packed_spec["obs_i"], packed_spec["OBS_I"], ("x5_id",))


def old_mask_i_to_new(old: np.ndarray, packed_spec: dict) -> np.ndarray:
    """Lift packed bound rows recorded before `use_target_bounds_x5` (the new entries read
    (-1, -1): not usable, like every empty consumable slot)."""
    new = _lift(old, packed_spec["mask_i"], packed_spec["MASK_I"], ("use_target_bounds_x5",))
    fs = packed_spec["mask_i"]["use_target_bounds_x5"]
    new[:, fs["offset"]:fs["offset"] + fs["len"]] = -1
    return new
