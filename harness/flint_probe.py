"""flint_probe.py -- does the LIVE game halve at The Flint?  (the development log 29.28)

The shipped Steamodded 1.0.0~BETA-1814a loses The Flint's halving (its Blind:modify_hand wrapper writes the halved chips / mult to the
globals only, the scoring parameters keep the unhalved base); the `balatrobot.lua` shim of 29.28 puts them back. This plays a short
run on the ACTIVE profile (seed FLNT0074: The Flint is the ante-2 boss), clears the five blinds before it with `set chips`, then plays
a pair at the Flint, and prints the score the game gave next to the engine's (replay_cli, the same commands).

    set CUDA_VISIBLE_DEVICES=-1
    engine-py\\.venv-run6\\Scripts\\python.exe harness\\flint_probe.py            (the game must be running: harness\\watch_gold.bat starts it)

Vanilla (and the engine): Pair of Kings = (10/2 + 20) x (2/2) = 25. Without the shim the game says 60 = (10 + 20) x 2.
The run is left at the main menu. Takes about two minutes at gamespeed 4.
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "engine-py", "python"))
import replay_cert as rc  # noqa: E402
import watch_play as wp  # noqa: E402

SEED = sys.argv[1] if len(sys.argv) > 1 else "FLNT0074"
print("active profile:", rc.rpc("profile", {}))
ls = wp.Lockstep(SEED, 1, "b_red", [], [], False)
if rc.rpc("gamestate").get("state") != "MENU":
    rc.rpc("menu")
    time.sleep(1.5)
rc.rpc("start", {"deck": "RED", "stake": "WHITE", "seed": SEED})
time.sleep(1.0)


def real(method, params=None):
    return wp._call_settle(method, params)


for i in range(5):  # ante 1: small, big, boss; ante 2: small, big
    real("select")
    ls.call({"cmd": "select_blind"})
    real("set", {"chips": 10_000_000})
    ls.call({"cmd": "set", "chips": 10_000_000})
    real("play", {"cards": [0]})
    ls.call({"cmd": "play", "positions": [0]})
    time.sleep(4.5)
    real("cash_out")
    ls.call({"cmd": "cash_out"})
    time.sleep(1.0)
    real("next_round")
    ls.call({"cmd": "end_shop"})
    time.sleep(0.5)
    gs = wp.settle_gamestate()
    print(f"blind {i + 1} cleared: game ante {gs.get('ante_num')} {gs.get('state')}, engine ante {ls.es['ante']} {ls.es['state']}")

real("select")
ls.call({"cmd": "select_blind"})
gs = rc.rpc("gamestate")
print("boss:", gs["blinds"]["boss"]["name"], "| engine:", ls.es["blinds"]["boss"]["name"])
es = ls.es
hand = [c["key"] for c in es["hand"]]
ranks = {}
for i, c in enumerate(hand):
    ranks.setdefault(c[2:], []).append(i)
pos = next((v[:2] for v in ranks.values() if len(v) >= 2), [0])
before = rc.rpc("gamestate")["round"]["chips"]
real("play", {"cards": pos})
d = ls.call({"cmd": "play", "positions": pos})
time.sleep(4.0)
after = wp.settle_gamestate(tries=20, delay=0.5)["round"]["chips"]
print(f"hand {hand}, played {pos}: the game scored {after - before}, the engine {d['chips'] - es['chips']}")
rc.rpc("menu")
ls.close()
