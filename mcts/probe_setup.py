import sys, os, random, itertools
sys.path.insert(0, "/workspace/balatro/engine-py/python")
import balatro_env as be

KING, TWO, THREE = 13, 2, 3
# realistic-ish strong setup: play throwaways, hold steel kings.
# hand = 2 plain throwaways + 6 steel kings (8 = hand_size)
hand = [(TWO,"none","spades"),(THREE,"none","hearts")] + [(KING,"steel","spades") for _ in range(6)]
JK = ["j_mime","j_blueprint","j_baron"]

def fresh():
    env = be.BalatroEnv({"stake":8,"unlock_mode":"full"})
    env.reset("PROBE001")
    env.step({"type":0})
    env.debug_build(JK, hand)
    return env

# Enumerate every possible play subset (all non-empty subsets of 8 hand slots,
# 1..5 cards) and record the single-hand score. This is the full action space
# a discovery/search agent sees at the setup SelectingHand.
base = fresh()
st = base.clone_state()
scores = []
for k in range(1,6):
    for combo in itertools.combinations(range(8), k):
        base.restore_state(st)
        try:
            o,r,term,trunc,m,info = base.step({"type":2,"cards":list(combo)})
        except Exception as e:
            continue
        s = info.get("last_play",{}).get("score",0.0)
        scores.append((s, combo))

scores.sort(reverse=True)
n = len(scores)
ge6 = sum(1 for s,_ in scores if s>=1e6)
ge5 = sum(1 for s,_ in scores if s>=1e5)
print(f"total legal single-plays: {n}")
print(f"fraction score>=1e6: {ge6}/{n} = {ge6/n:.2%}")
print(f"fraction score>=1e5: {ge5}/{n} = {ge5/n:.2%}")
print("top 5:", [(f'{s:.2e}',c) for s,c in scores[:5]])
print("bottom 5:", [(f'{s:.2e}',c) for s,c in scores[-5:]])

# Uniform-random single play: expected clear rate
import statistics
rand_clear = ge6/n
print(f"\nUniform-random single play clears 1e6 with prob {rand_clear:.2%}")
