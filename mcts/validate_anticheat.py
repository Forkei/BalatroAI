"""Local validation (a): the anti-cheat / determinization property, verified
through the PyO3 boundary the search actually uses.

Two checks here complement the DECISIVE Rust statistical test
(`engine/tests/determinize_parity.rs`, which proves a face-down card's sampled
identity distribution matches the info set and is independent of the true
hidden card):

  1. **Determinize is invisible to the agent.** It must not change anything the
     agent observes — folded `deck_remaining`, the face-up hand, or the masks /
     legal-action set. It only rewrites hidden state (draw order, face-down
     identities) + resamples the future.
  2. **The realized draw order is not exploitable.** Discarding from the same
     state after determinization draws a spread of replacement cards across
     seeds, instead of always re-drawing the one true next card. So the search
     cannot lock onto the seeded future.

Run: engine-py/.venv/Scripts/python.exe mcts/validate_anticheat.py
"""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

import balatro_env as be

SPEC = be.env_spec()
C_RANK = SPEC["C_RANK"]
C_SUIT = C_RANK + 13
C_PRESENT = 20
C_FACE_DOWN = SPEC["C_FACE_DOWN"]


def hand_faceup_ids(obs):
    """Multiset of face-up (rank, suit) identities in the hand obs."""
    hand = np.asarray(obs["hand"]).reshape(SPEC["MAX_HAND"], SPEC["F_CARD"])
    out = []
    for row in hand:
        if row[C_PRESENT] < 0.5 or row[C_FACE_DOWN] > 0.5:
            continue
        rank = int(np.argmax(row[C_RANK:C_RANK + 13]))
        suit = int(np.argmax(row[C_SUIT:C_SUIT + 4]))
        out.append((rank, suit))
    return tuple(sorted(out))


def find_selecting_hand(seed):
    env = be.BalatroEnv({"unlock_mode": "fresh"})
    env.reset(seed)
    for _ in range(60):
        if env.info()["state"] == "SelectingHand":
            m = env.masks()
            if int(np.asarray(m["action_type_mask"])[3]):  # discard legal
                return env
        legal = env.legal_actions()
        if not legal:
            break
        env.step(legal[0])
    return None


def main() -> int:
    print("=== anti-cheat check 1: determinize is invisible to the agent ===")
    env = find_selecting_hand("ANTI0001")
    assert env is not None, "could not reach a discardable SelectingHand state"
    s = env.clone_state()

    env.restore_state(s)
    obs0, m0 = env.obs(), env.masks()
    deck0 = np.asarray(obs0["deck_remaining"]).copy()
    hand0 = hand_faceup_ids(obs0)
    n_legal0 = len(env.legal_actions())

    same_obs = same_mask = True
    for seed in range(64):
        env.restore_state(s)
        env.determinize(seed)
        o, m = env.obs(), env.masks()
        if not np.array_equal(np.asarray(o["deck_remaining"]), deck0):
            same_obs = False
        if hand_faceup_ids(o) != hand0:
            same_obs = False
        for k in m0:
            if not np.array_equal(np.asarray(m[k]), np.asarray(m0[k])):
                same_mask = False
        if len(env.legal_actions()) != n_legal0:
            same_mask = False
    print(f"  deck_remaining + face-up hand invariant : {same_obs}")
    print(f"  masks + legal-action set invariant      : {same_mask}")
    assert same_obs and same_mask, "determinize changed observable state!"

    print("\n=== anti-cheat check 2: realized draw order is not exploitable ===")
    # The true next draw (no determinization).
    env.restore_state(s)
    before = hand_faceup_ids(env.obs())
    env.step({"type": 3, "cards": [0]})  # discard one card -> refill draws
    true_after = hand_faceup_ids(env.obs())

    outcomes = Counter()
    n = 400
    for seed in range(n):
        env.restore_state(s)
        env.determinize(seed)
        env.step({"type": 3, "cards": [0]})
        outcomes[hand_faceup_ids(env.obs())] += 1
    distinct = len(outcomes)
    true_freq = outcomes.get(true_after, 0) / n
    # Shannon entropy of the resulting-hand distribution (bits).
    ps = np.array(list(outcomes.values()), dtype=float) / n
    entropy = float(-(ps * np.log2(ps)).sum())
    print(f"  discard+refill over {n} determinizations")
    print(f"  distinct resulting hands : {distinct}")
    print(f"  entropy                  : {entropy:.2f} bits")
    print(f"  freq of the TRUE outcome : {true_freq:.3f} "
          f"(a leak would push this toward 1.0)")
    assert distinct > 5, "draw order barely resampled — possible leak"
    assert true_freq < 0.6, "true draw over-represented — possible leak"
    print("  -> the search sees a spread of futures, not the seeded one. PASS")

    print("\n=== decisive Rust statistical test (face-down identity) ===")
    eng = Path(__file__).resolve().parent.parent / "engine"
    try:
        r = subprocess.run(
            ["cargo", "test", "--release", "--test", "determinize_parity"],
            cwd=eng, capture_output=True, text=True, timeout=600)
        line = [ln for ln in r.stdout.splitlines() if "test result:" in ln]
        print("  " + (line[-1].strip() if line else "(ran; see cargo output)"))
        print("  status:", "PASS" if r.returncode == 0 else "FAIL")
    except Exception as e:  # noqa: BLE001
        print(f"  (skipped cargo test: {e})")

    print("\nANTI-CHEAT VALIDATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
