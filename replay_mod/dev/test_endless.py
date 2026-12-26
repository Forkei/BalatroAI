"""Regression for 97NRJ29H. Pass the original ZIP to check the full recording too."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile

MOD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MOD.parent / "harness"))
from replay_lib import compute_moments

# Keep the original positions, including a second visit to ante 8.
moves = [dict(i=i, kind="skip") for i in range(1, 482)]
for i, blind, total, score, hand, left in [
    (323, "Amber Acorn", 315252, 315252, "Pair", 4),
    (351, "The Water", 737219, 737219, "Pair", 4),
    (478, "The Eye", 320910, 2592, "Two Pair", 4),
    (479, "The Eye", 328560, 7650, "High Card", 3),
    (480, "The Eye", 328560, 0, "Pair", 2),
    (481, "The Eye", 328560, 0, "Pair", 1),
]:
    eye = blind == "The Eye"
    moves[i-1].update(kind="play", boss=True, blind=blind, ante=12 if eye else 8,
                      req=1200000000 if eye else 200000, hands_left=left, hands_total=5 if eye else 4,
                      play=dict(hand=hand, score=score), score_after=total, cleared=not eye or i == 481,
                      state_after="GAME_OVER" if i == 481 else "SELECTING_HAND" if eye else "ROUND_EVAL")
r = dict(schema="balatro-replay/2", moves=moves, header=dict(result=dict(outcome="WON", ante=12)),
         moments=[dict(k="win", m=481)], ante_bands=[])
if len(sys.argv) > 1:
    with zipfile.ZipFile(sys.argv[1]) as z:
        r = json.loads(z.read(next(n for n in z.namelist() if n.split("/")[-1] == "replay.json")))
marks = compute_moments(r["moves"], r["header"])
assert [x["m"] for x in marks if x["k"] == "win"] == [323]
assert marks[-1]["l"] == "Run lost at ante 12 to The Eye after 481 moves"
assert not any(x["m"] == 481 and x["k"] in ("blind_clear", "close_call") for x in marks)
lua = """
local raw=io.read("*a")
local R={host={fs={read=function() return raw end}}}
for _,k in ipairs({"json","moments","store"}) do R[k]=assert(loadfile("src/"..k..".lua"))(R) end
local r=assert(R.store.load("sample"))
local summary=R.store.describe(r,"sample")
assert(summary.outcome=="WON" and summary.ante==12)
io.write(R.json.encode(r.moments))
"""
output = subprocess.check_output(["luajit", "-e", lua], cwd=MOD, input=json.dumps(r).encode())
assert json.loads(output) == marks
print("PASS Lua and Python agree on", len(marks), "moments, win at 323 and loss at 481")
