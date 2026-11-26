"""Digest the DICT API over a recorded action trace (build-to-build regression).

Replays a trace (``test_array_equivalence.py`` format) through
``BalatroVecEnv.step`` and prints one sha256 per step over obs bytes, mask
bytes, rewards, terminated/truncated and the per-env info fields. Run it under
two builds (e.g. ``PYTHONPATH=<old build dir>`` vs the new one) and diff the
output: identical lines == the dict API is bit-for-bit unchanged.

    python dict_api_digest.py TRACE.npz [stake] [deck]  > digest_new.txt
"""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "6")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import balatro_env as be  # noqa: E402
from policy import actions_to_dicts  # noqa: E402

# Same schedule constants as test_array_equivalence.py (duplicated so this
# script runs against builds that predate the array API / packed.py).
CURR_AT, RUNG_AT = 100, 180
CURR_SEEDS = [f"HARD{i:04d}" for i in range(40)]
CURR_PROB = 0.35
RUNGS = [
    {"kind": "start", "jokers": ["j_joker", "j_greedy_joker"], "ante": 3,
     "win_ante": 8, "dollars": 30.0},
    {"kind": "hand", "jokers": ["j_blueprint", "j_baron"], "ante": 4},
]
RUNG_PROBS = [0.10, 0.05]


def apply_schedule(vec, step):
    if step == CURR_AT:
        vec.set_curriculum(CURR_SEEDS, CURR_PROB)
    if step == RUNG_AT:
        vec.set_rung_curriculum(RUNGS, RUNG_PROBS)


def fill_fallbacks(dicts, vec):
    for i, d in enumerate(dicts):
        if d is None:
            dicts[i] = vec.legal_actions(i)[0]


def main(path, cfg):
    t = np.load(path)
    S, n = t["a_type"].shape
    vec = be.BalatroVecEnv(n, cfg)
    obs, mask, infos = vec.reset([int(x) for x in t["seeds"]])
    sched = bool(t["schedule"]) if "schedule" in t.files else True
    keys = ("seed", "ante", "round", "won", "state", "blind", "chips", "blind_chips", "dollars",
            "hands_left", "discards_left", "steps", "unlock_count", "rung", "blind_cleared",
            "final_ante", "final_won", "final_rung", "reset_seed")
    for s in range(S):
        if sched:
            apply_schedule(vec, s)
        arr = [t[k][s] for k in ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")]
        dicts = actions_to_dicts(*arr, np.asarray(obs["consumables_id"]), np.asarray(obs["pack_id"]))
        fill_fallbacks(dicts, vec)
        obs, rew, term, trunc, mask, infos = vec.step(dicts)
        h = hashlib.sha256()
        for k in sorted(obs):
            h.update(k.encode())
            h.update(np.ascontiguousarray(obs[k]).tobytes())
        for k in sorted(mask):
            h.update(k.encode())
            h.update(np.ascontiguousarray(mask[k]).tobytes())
        h.update(np.asarray(rew).tobytes() + np.asarray(term).tobytes() + np.asarray(trunc).tobytes())
        h.update(json.dumps([[i.get(k) for k in keys] for i in infos], default=str).encode())
        print(f"{s} {h.hexdigest()}")


if __name__ == "__main__":
    cfg = {"unlock_mode": "random", "stake": int(sys.argv[2]) if len(sys.argv) > 2 else 1}
    if len(sys.argv) > 3:
        cfg["deck"] = sys.argv[3]
    main(sys.argv[1], cfg)
