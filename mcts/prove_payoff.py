import sys, os
sys.path.insert(0, "/workspace/balatro/engine-py/python")
import balatro_env as be

def build_and_play(jokers, hand, stake=8, play_idx=None, seed="PAYOFF01"):
    env = be.BalatroEnv({"stake": stake, "unlock_mode": "full"})
    obs, mask, info = env.reset(seed)
    # advance into SelectingHand
    obs, r, term, trunc, mask, info = env.step({"type": 0})  # select_blind
    assert info["state"] == "SelectingHand", info["state"]
    env.debug_build(jokers, hand)
    mask = env.masks()
    # play_idx defaults to the single lowest (throwaway) card index
    if play_idx is None:
        play_idx = [0]
    obs, r, term, trunc, mask, info = env.step({"type": 2, "cards": play_idx})
    lp = info.get("last_play", {})
    return lp, info

KING, TWO = 13, 2
# 7 held Steel Kings + 1 plain throwaway (index 0) to play
hand = [(TWO, "none", "spades")] + [(KING, "steel", "spades") for _ in range(7)]

for label, jk in [
    ("Baron only",                 ["j_baron"]),
    ("Baron+Blueprint",            ["j_blueprint", "j_baron"]),
    ("Baron+Blueprint+Mime",       ["j_mime", "j_blueprint", "j_baron"]),
]:
    lp, info = build_and_play(jk, hand)
    print(f"{label:28s} -> score={lp.get('score'):.3e}  chips={lp.get('chips')}  mult={lp.get('mult'):.3e}  hand={lp.get('hand')}")
