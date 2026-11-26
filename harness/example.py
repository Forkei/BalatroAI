"""Minimal balatrobot client example: connect, start a seeded run, read gamestate.

Prereq: the game must be up with the API server running:
    uvx balatrobot@1.5.2 serve --fast --no-audio

Then:
    python example.py
"""

import json
import urllib.request

URL = "http://127.0.0.1:12346"


def call(method: str, params: dict | None = None, timeout: float = 120.0):
    """One JSON-RPC 2.0 call. Blocks until the game finishes the action."""
    payload = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": 1}
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    if "error" in out:
        raise RuntimeError(f"{method}: {out['error']}")
    return out["result"]


if __name__ == "__main__":
    print("health:", call("health"))

    # Start a run. Requires MENU state — if a run is already active, call("menu") first.
    state = call("gamestate")
    if state["state"] != "MENU":
        call("menu")

    call("start", {"deck": "RED", "stake": "WHITE", "seed": "TESTSEED"})

    # start() returns at blind-select; select the Small Blind to get cards dealt.
    call("select")

    gs = call("gamestate")
    hand = [c["key"] for c in gs["hand"]["cards"]]
    print("seed:", gs["seed"], "ante:", gs["ante_num"], "state:", gs["state"])
    print("hand:", hand)
    # Expected for TESTSEED (matches balatro-engine):
    # ['H_A', 'H_K', 'D_Q', 'S_9', 'C_9', 'C_5', 'D_5', 'C_4']
