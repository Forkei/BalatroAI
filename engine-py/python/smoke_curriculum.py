"""Validate the reverse-curriculum start-state injection mechanics."""
import sys, itertools
sys.path.insert(0, "/workspace/balatro/engine-py/python")
import balatro_env as be

KING = 13
HAND = [(2, "none", "spades")] + [(KING, "steel", "spades") for _ in range(7)]


def best_play(env, n_j):
    """max single-play score; optionally after each single MoveJoker."""
    st = env.clone_state(); best = 0.0
    for k in range(1, 6):
        for c in itertools.combinations(range(8), k):
            env.restore_state(st)
            try:
                _, _, _, _, _, info = env.step({"type": 2, "cards": list(c)})
            except Exception:
                continue
            best = max(best, info.get("last_play", {}).get("score", 0.0))
    env.restore_state(st)
    return best


print("=== 1. hand-rung ante rescale (blind wall grows with ante) ===")
for ante in (1, 9):
    e = be.BalatroEnv({"stake": 8, "unlock_mode": "full"})
    e.reset("SMOKE01"); e.step({"type": 0})
    e.debug_build(["j_mime", "j_blueprint", "j_baron"], HAND, ante)
    info = e.info()
    print(f"  ante={ante}: blind_chips={info['blind_chips']:.3e} "
          f"state={info['state']}")

print("=== 2. R0 fires / R1 dormant (via single env) ===")
e = be.BalatroEnv({"stake": 8, "unlock_mode": "full"})
e.reset("SMOKE02"); e.step({"type": 0})
e.debug_build(["j_mime", "j_blueprint", "j_baron"], HAND, 9)
print(f"  R0 positioned best play = {best_play(e, 3):.3e} (expect >1e6)")
e = be.BalatroEnv({"stake": 8, "unlock_mode": "full"})
e.reset("SMOKE02"); e.step({"type": 0})
e.debug_build(["j_baron", "j_mime", "j_blueprint"], HAND, 9)
print(f"  R1 mis-ordered best play = {best_play(e, 3):.3e} (expect <1e6)")

print("=== 3. R2 shop acquisition flow ===")
e = be.BalatroEnv({"stake": 8, "unlock_mode": "full"})
e.reset("SMOKE03")
e.debug_build_shop(["j_mime", "j_blueprint"],
                   [(KING, "steel", "spades") for _ in range(18)],
                   ["j_baron"], 9, 20.0, "bl_ox")
info = e.info()
print(f"  after inject: state={info['state']} dollars={info['dollars']} "
      f"blind_chips={info.get('blind_chips')}")
# buy Baron (shop row 0), end shop, select boss, then play holding kings
_, _, _, _, _, info = e.step({"type": 8, "index": 0})  # buy
print(f"  after buy: jokers now {len(e.obs()['jokers_id'])} slots; "
      f"state={info['state']}")
_, _, _, _, _, info = e.step({"type": 15})  # end_shop
print(f"  after end_shop: state={info['state']} blind={info['blind']}")
_, _, _, _, _, info = e.step({"type": 0})   # select_blind (boss)
print(f"  after select_blind: state={info['state']} "
      f"blind={info['blind']} blind_chips={info['blind_chips']:.3e}")
b = best_play(e, 3)
print(f"  R2 best play after acquiring Baron = {b:.3e} (expect >1e6)")

print("=== 4. vec-env curriculum (set_rung_curriculum) ===")
R0 = {"kind": "hand", "ante": 9,
      "jokers": ["j_mime", "j_blueprint", "j_baron"], "hand": HAND}
R2 = {"kind": "shop", "ante": 9, "dollars": 20.0, "boss": "bl_ox",
      "jokers": ["j_mime", "j_blueprint"], "shop_jokers": ["j_baron"],
      "deck": [(KING, "steel", "spades") for _ in range(18)]}
vec = be.BalatroVecEnv(8, {"unlock_mode": "full", "stake": 8})
vec.set_rung_curriculum([R0, R2], [0.5, 0.5])
obs, mask, infos = vec.reset(list(range(8)))
rungs = [int(i.get("rung", -99)) for i in infos]
states = [i["state"] for i in infos]
njok = (obs["jokers_id"] > 0).sum(1).tolist()
print(f"  reset rungs={rungs}")
print(f"  states={states}")
print(f"  joker counts per env={njok} (hand rung=3, shop rung=2)")
print("SMOKE DONE")
