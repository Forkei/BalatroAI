import sys, numpy as np
sys.path.insert(0, "/workspace/balatro/engine-py/python")
import balatro_env as be
KING,TWO,THREE = 13,2,3
hand = [(TWO,"none","spades"),(THREE,"none","hearts")] + [(KING,"steel","spades") for _ in range(6)]
env = be.BalatroEnv({"stake":8,"unlock_mode":"full"})
env.reset("OBSCHK01"); env.step({"type":0})
env.debug_build(["j_mime","j_blueprint","j_baron"], hand)
obs = env.obs(); m = env.masks()
keys = be.catalog_keys()
jids = [int(x) for x in obs["jokers_id"] if int(x) >= 0]
print("jokers_id ->", [keys[i] if 0<=i<len(keys) else i for i in jids])
print("hand rows (nonzero):", int((obs['hand'].sum(axis=1)!=0).sum()))
print("play action legal:", bool(m["action_type_mask"][2]))
print("card_mask sum (selectable):", int(np.sum(m["card_mask"])))
print("obs finite:", bool(np.isfinite(obs['hand']).all() and np.isfinite(obs['jokers']).all() and np.isfinite(obs['global']).all()))
