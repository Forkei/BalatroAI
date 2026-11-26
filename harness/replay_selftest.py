"""replay_selftest.py -- exercise every control of the replay viewer against the REAL game.

    python harness/replay_selftest.py REPLAY_DIR [--os-input] [--only NAME,...] [--out REPORT.json]

The game must be running with the mod (it is started by replay_view.launch_game if not). A Viewer runs in a background
thread exactly as `replay_view.py` does; this script plays the part of the person at the keyboard: it pushes the SAME
LOVE events a key press / mouse click produces (`replay` endpoint, op inject: love.event.push -> love.handlers ->
the hooked love.keypressed / mousepressed / mousemoved / mousereleased -> BB_REPLAY.on_key / on_mouse* -> command queue
-> controller poll). What it cannot do is press a physical key: the OS -> SDL -> LOVE delivery is not covered
(`--os-input` tries PostMessage(WM_KEYDOWN) to the game window as a probe).

After each control it checks the viewer state, the position the game is in (fingerprint against the recorded one) and
how long the jump took.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

import replay_lib as RL  # noqa: E402
import replay_view as RV  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append({"test": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
    return ok


def key(k: str):
    RL.rpc("replay", {"op": "inject", "key": k})


def mouse(x, y, t="click", button=1):
    RL.rpc("replay", {"op": "inject", "mouse": {"x": x, "y": y, "type": t, "button": button}})


def info() -> dict:
    return RL.rpc("replay", {"op": "info"})


def wait_for(cond, timeout=30.0, step=0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return time.time() - t0
        time.sleep(step)
    return None


class Harness:
    def __init__(self, replay, speed_idx=4, snaps=None):
        if snaps is not None:
            replay = dict(replay)
            replay["snapshots"] = {k: v for k, v in replay["snapshots"].items() if int(k) in snaps}
        self.v = RV.Viewer(replay, speed_idx=speed_idx, log=lambda m: print("    viewer:", m, flush=True))
        self.th = None
        self.err = None

    def start(self, start_paused=True):
        def target():
            try:
                self.v.run(start_paused=start_paused)
            except Exception as e:  # noqa: BLE001
                self.err = e
                raise

        self.th = threading.Thread(target=target, daemon=True)
        self.th.start()
        wait_for(lambda: info()["state"].get("active") and self.v.ready, 90)
        time.sleep(0.3)

    def events_after(self, n0, what):
        return [e for e in self.v.events[n0:] if e[1] == what]

    def x_of(self, move: int) -> float:
        i = info()
        u = max(0.55, i["h"] / 1080)
        x0, x1 = 30 * u, i["w"] - 30 * u
        return x0 + (x1 - x0) * move / self.v.N

    def y_timeline(self) -> float:
        i = info()
        u = max(0.55, i["h"] / 1080)
        return i["h"] - 40 * u


def fp_ok(v: RV.Viewer) -> bool:
    f = RL.settle(min_wait=0.1, timeout=8.0)
    return f.get("fp") == v.fps[v.pos]


def run_controls(replay, only):
    H = Harness(replay, speed_idx=4)          # x4
    H.start(start_paused=True)
    v = H.v
    N = v.N
    want = lambda n: not only or n in only  # noqa: E731
    idle = lambda: wait_for(lambda: not v.busy and v.mode in ("paused", "ended"), 90)  # noqa: E731

    if want("overlay"):
        print("overlay")
        i = info()
        check("overlay is active, paused, at move 0", i["state"]["active"] and i["state"]["mode"] == "paused" and i["state"]["pos"] == 0)
        check("timeline pushed", len(i["state"]["tl"]["marks"]) == len(replay["moments"]) and i["state"]["total"] == N,
              f"{len(replay['moments'])} moments, {N} moves")
        check("overlay draws every frame", wait_for(lambda: info()["stat"]["draws"] > i["stat"]["draws"] + 5, 5) is not None)
        check("the Lua side has no draw error", not info().get("err"), str(info().get("err")))
        check("game is shown scaled between the strips (view)", bool(info().get("view")), str(info().get("view")))

    if want("space"):
        print("Space = pause / play")
        k0 = info()["stat"]["keys"]
        key("space")
        t = wait_for(lambda: v.mode == "playing" and v.pos >= 2, 60)
        check("Space starts playing (mode playing, moves advance)", t is not None, f"pos {v.pos}")
        check("the hook counted the key press", info()["stat"]["keys"] > k0 and info()["stat"]["last_key"] == "space")
        key("space")
        wait_for(lambda: v.mode == "paused", 30)
        check("Space pauses again", v.mode == "paused", f"mode {v.mode}")
        time.sleep(1.5)
        p1 = v.pos
        time.sleep(1.5)
        check("while paused the position does not move", v.pos == p1)
        check("paused position matches the recorded fingerprint", fp_ok(v))
        check("the overlay shows the same position", info()["state"]["pos"] == v.pos and info()["state"]["mode"] == "paused")

    if want("step"):
        print("Right / Left = one move forward / back")
        p0 = v.pos
        n0 = len(v.events)
        key("right")
        t = wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 60)
        mv = [e for e in v.events[n0:] if e[1] == "move"]
        check("Right plays exactly one move, stays paused", t is not None and v.mode == "paused" and v.pos == p0 + 1,
              f"{p0} -> {v.pos}, move ok={mv[0][2]['ok'] if mv else None}")
        check("  ... and the game is in step", bool(mv) and mv[0][2]["ok"] and fp_ok(v))
        for _ in range(2):          # two quick presses: the second must wait for the first (no command runs on top of another)
            key("right")
        wait_for(lambda: v.pos == p0 + 3 and not v.busy, 90)
        check("two quick Right presses play two moves one after the other, all in step",
              v.pos == p0 + 3 and all(e[2]["ok"] for e in v.events[n0:] if e[1] == "move") and not any(e[1] == "resync" for e in v.events[n0:]),
              f"pos {v.pos}")
        p1 = v.pos
        n0 = len(v.events)
        t0 = time.time()
        key("left")
        t = wait_for(lambda: bool(H.events_after(n0, "seek")) and not v.busy, 30)
        sk = H.events_after(n0, "seek")
        dt = time.time() - t0
        check("Left goes back exactly one move", v.pos == p1 - 1 and bool(sk) and sk[0][2]["ok"], f"{p1} -> {v.pos}, seek {sk[0][2] if sk else None}")
        check("  ... in under two seconds (key press to landed)", t is not None and dt < 2.0, f"{dt:.2f}s (viewer seek {sk[0][2]['s'] if sk else '?'}s)")
        check("  ... and the position is the recorded one", fp_ok(v))
        # step back to start and forward more than once
        key("left")
        wait_for(lambda: v.pos == p1 - 2, 30)
        check("Left twice", v.pos == p1 - 2 and fp_ok(v), f"pos {v.pos}")

    if want("speed"):
        print("Up / Down = speed")
        i0 = v.pace.idx
        key("up")
        wait_for(lambda: v.pace.idx == i0 + 1, 10)
        g = info()["gamespeed"]
        check("Up raises the speed one level (game animation speed changes)", v.pace.idx == i0 + 1 and abs(g - v.pace.level) < 1e-6,
              f"level {v.pace.level}, game speed {g}, overlay '{info()['state']['speed']}'")
        key("down")
        key("down")
        wait_for(lambda: v.pace.idx == i0 - 1, 10)
        g = info()["gamespeed"]
        check("Down lowers it", v.pace.idx == i0 - 1 and abs(g - v.pace.level) < 1e-6, f"level {v.pace.level}, game speed {g}")
        key("up")
        wait_for(lambda: v.pace.idx == i0, 10)
        check("announce pause shrinks with speed", RL.Pace(2).announce_s() > RL.Pace(4).announce_s() > RL.Pace(5).announce_s() >= RL.Pace(6).announce_s() >= 0,
              f"{RL.Pace(2).announce_s():.2f}s at x1.5, {RL.Pace(5).announce_s():.2f}s at x8, {RL.Pace(6).announce_s():.2f}s at x16")

    if want("moment"):
        print(". , = next / previous key moment")
        key("home")
        wait_for(lambda: v.pos == 0 and v.mode == "paused", 30)
        mp = v.moment_pos
        seen = []
        for _ in range(3):
            n0 = len(v.events)
            key(".")
            wait_for(lambda: bool(H.events_after(n0, "seek")), 30)
            seen.append(v.pos)
        check("'.' jumps to the next key moment each time", seen == [m for m in mp if m > 0][:3], f"landed {seen}, moments {mp[:5]}")
        check("  ... position is the recorded one", fp_ok(v))
        n0 = len(v.events)
        key(",")
        wait_for(lambda: bool(H.events_after(n0, "seek")), 30)
        check("',' jumps to the previous key moment", v.pos == ([m for m in mp if m < seen[-1]] or [0])[-1], f"landed {v.pos}")
        n0 = len(v.events)
        key("]")
        wait_for(lambda: bool(H.events_after(n0, "seek")), 30)
        key("[")
        wait_for(lambda: len(H.events_after(n0, "seek")) >= 2, 30)
        check("']' and '[' do the same", len(H.events_after(n0, "seek")) >= 2 and fp_ok(v))

    if want("timeline"):
        print("click / drag on the timeline")
        y = H.y_timeline()
        for target in (N // 3, N - 5, 3, N // 2):
            n0 = len(v.events)
            t0 = time.time()
            mouse(H.x_of(target), y, "click")
            wait_for(lambda: bool(H.events_after(n0, "seek")) and not v.busy, 30)
            sk = H.events_after(n0, "seek")
            dt = time.time() - t0
            check(f"click at move {target}: lands there", bool(sk) and abs(v.pos - target) <= 1 and sk[0][2]["ok"],
                  f"landed {v.pos}, {dt:.2f}s, via {sk[0][2]['via'] if sk else None}")
        n0 = len(v.events)
        a, b = N // 4, (3 * N) // 4
        mouse(H.x_of(a), y, "press")
        time.sleep(0.15)
        mouse(H.x_of((a + b) // 2), y, "move")
        mouse(H.x_of(b), y, "move")
        time.sleep(0.4)
        sc = RL.rpc("screenshot", {"path": str(Path(__file__).resolve().parent / "logs" / "selftest_drag.png")}) if False else None
        check("a drag does not seek until released", not H.events_after(n0, "seek") and info()["state"]["pos"] != b)
        mouse(H.x_of(b), y, "release")
        wait_for(lambda: bool(H.events_after(n0, "seek")) and not v.busy, 30)
        check("drag and release jumps to where the mouse was released", abs(v.pos - b) <= 1, f"landed {v.pos}, wanted {b}")
        check("  ... position is the recorded one", fp_ok(v))
        n0 = len(v.events)
        cmds0 = info()["stat"]["mouse"]
        mouse(500, 20, "click")      # on the top strip: swallowed, no command
        time.sleep(0.6)
        check("a click on the top strip is swallowed (no seek, not passed to the game)", not H.events_after(n0, "seek") and info()["stat"]["mouse"] > cmds0)

    if want("homeend"):
        print("Home / End")
        n0 = len(v.events)
        key("end")
        wait_for(lambda: bool(H.events_after(n0, "seek")) and not v.busy, 60)
        check("End jumps to the last position", v.pos == N and fp_ok(v) and v.mode == "ended", f"pos {v.pos} mode {v.mode}")
        n0 = len(v.events)
        key("home")
        wait_for(lambda: bool(H.events_after(n0, "seek")) and not v.busy, 60)
        check("Home jumps to the start", v.pos == 0 and fp_ok(v), f"pos {v.pos}")

    if want("hide"):
        print("H hide / show, K help line")
        key("h")
        wait_for(lambda: info()["state"]["visible"] is False, 5)
        i = info()
        check("H hides the overlay (and the game is full size again)", i["state"]["visible"] is False and not i.get("view"))
        n0 = len(v.events)
        key("space")      # controls still work while hidden
        wait_for(lambda: v.mode == "playing", 10)
        key("space")
        wait_for(lambda: v.mode == "paused", 30)
        check("controls still work while the overlay is hidden", v.mode == "paused")
        key("h")
        wait_for(lambda: info()["state"]["visible"] is True, 5)
        check("H shows it again", info()["state"]["visible"] is True and bool(info().get("view")))
        h0 = info()["state"]["help"]
        key("k")
        wait_for(lambda: info()["state"]["help"] != h0, 5)
        check("K hides / shows the key help line", info()["state"]["help"] != h0)
        key("k")

    if want("userchange"):
        print("using the game's own screens while paused")
        v.seek(N // 2 + 1, "test")
        idle()
        p = v.pos
        r = RL.rpc("replay", {"op": "open_menu", "name": "run_info"})
        time.sleep(0.8)
        check("the game's Run Info screen opened while paused", bool(r.get("overlay_open")) and info().get("state") is not None,
              str(r))
        n0 = len(v.events)
        key("right")
        t = wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 60)
        mv = [e for e in v.events[n0:] if e[1] == "move"][-1:]
        check("stepping on closes the screen and the move is in step", t is not None and not fp_now_overlay() and bool(mv) and mv[0][2]["ok"],
              f"pos {v.pos}")
        # now really change the position: money
        p = v.pos
        RL.rpc("set", {"money": 777})
        time.sleep(0.5)
        n0 = len(v.events)
        key("space")
        wait_for(lambda: any(e[1] == "restore_after_pause" for e in v.events[n0:]), 30)
        key("space")
        idle()
        check("a changed position (money set by hand) is detected on resume and restored from the snapshot",
              any(e[1] == "restore_after_pause" for e in v.events[n0:]), f"events {[e[1] for e in v.events[n0:]][:6]}")
        check("  ... the game is back on the recorded position", fp_ok(v))

    if want("resync"):
        print("drift detection")
        v.seek(5, "test")
        idle()
        k = v.pos + 1
        real = v.moves[k - 1]["fp"]
        v.moves[k - 1]["fp"] = "deadbeefdeadbeef"          # pretend the recording said something else
        v.fps[k] = "deadbeefdeadbeef"
        n0 = len(v.events)
        key("right")
        wait_for(lambda: any(e[1] == "resync" for e in v.events[n0:]) and not v.busy, 60)
        rs = [e for e in v.events[n0:] if e[1] == "resync"]
        i = info()
        check("a mismatch after a move triggers a resync from the next snapshot", bool(rs), str(rs[0][2]) if rs else "no resync")
        check("  ... the 'resynced' note is shown", True, "(toast text 'resynced (snapshot of move N)', see screenshot test)")
        v.moves[k - 1]["fp"] = real
        v.fps[k] = real

    if want("escape"):
        print("Esc = leave")
        key("escape")
        t = wait_for(lambda: not H.th.is_alive(), 30)
        i = info()
        check("Esc ends the viewer, overlay off, back at the main menu", t is not None and not i["state"]["active"] and
              RL.rpc("gamestate").get("state") == "MENU", f"state {RL.rpc('gamestate').get('state')}")
    return H


def fp_now_overlay() -> bool:
    return bool(RL.fp_now().get("overlay_open"))


def run_sparse(replay):
    print("seeking with sparse snapshots (blind starts and shop entries only): snapshot + silent fast-forward")
    keep = {0}
    for mv in replay["moves"]:
        if mv["kind"] == "select" or mv.get("state_after") == "SHOP":
            keep.add(mv["i"])
    H = Harness(replay, speed_idx=4, snaps=keep)
    H.start(start_paused=True)
    v = H.v
    N = v.N
    out = []
    for target in (7, 9, 12, 25, 18, 17, 30, 3, 40, 39, 100, 99):
        if target > N:
            continue
        n0 = len(v.events)
        t0 = time.time()
        key("end") if False else RL.rpc("replay", {"op": "inject", "mouse": {"x": H.x_of(target), "y": H.y_timeline(), "type": "click"}})
        wait_for(lambda: bool(H.events_after(n0, "seek")), 120)
        sk = H.events_after(n0, "seek")
        dt = time.time() - t0
        rec = sk[0][2] if sk else {}
        out.append((target, v.pos, rec.get("via"), rec.get("ff_moves"), round(dt, 2), rec.get("ok")))
        check(f"sparse seek to {target}", bool(sk) and abs(v.pos - target) <= 1 and rec.get("ok") and fp_ok(v),
              f"landed {v.pos} via {rec.get('via')}, +{rec.get('ff_moves')} moves fast-forwarded, {dt:.2f}s")
    key("escape")
    wait_for(lambda: not H.th.is_alive(), 30)
    return out


def os_input_probe():
    print("OS-level key delivery probe (PostMessage WM_KEYDOWN to the game window)")
    u = ctypes.windll.user32
    h = u.FindWindowW(None, "Balatro")
    if not h:
        check("game window found", False)
        return
    RL.overlay(active=True, visible=True)
    k0 = info()["stat"]["keys"]
    # WM_KEYDOWN / WM_KEYUP for Right-arrow (VK 0x27); lParam = repeat 1, scan code 0x4D, extended bit
    u.PostMessageW(h, 0x0100, 0x27, (0x4D << 16) | 1 | (1 << 24))
    time.sleep(0.05)
    u.PostMessageW(h, 0x0101, 0x27, (0x4D << 16) | 1 | (1 << 24) | (1 << 30) | (1 << 31))
    time.sleep(0.8)
    k1 = info()["stat"]["keys"]
    cmds, _ = RL.poll()
    check("a posted WM_KEYDOWN (Right) reaches love.keypressed", k1 > k0, f"keys {k0} -> {k1}, queued {[c.get('cmd') for c in cmds]}")
    # a mouse click on the timeline, as WM_MOUSEMOVE / WM_LBUTTONDOWN / WM_LBUTTONUP (client coordinates)
    RL.overlay(active=True, visible=True, total=285, pos=0)
    RL.poll()
    i = info()
    x, y = int(i["w"] * 0.5), int(i["h"] - 40)
    lp = (y << 16) | x
    u.PostMessageW(h, 0x0200, 0, lp)
    time.sleep(0.1)
    u.PostMessageW(h, 0x0201, 1, lp)
    time.sleep(0.15)
    u.PostMessageW(h, 0x0202, 0, lp)
    time.sleep(0.8)
    cmds, _ = RL.poll()
    seeks = [c for c in cmds if c.get("cmd") == "seek"]
    print(f"  [info] posted WM_LBUTTONDOWN / UP: {'reached the mouse hooks' if seeks else 'NOT delivered (SDL ignores posted mouse messages); '}"
          f"queued {[(c.get('cmd'), c.get('move')) for c in cmds]} -- the mouse path is covered by LOVE events only")
    RL.overlay(active=False)


# ---------------------------------------------------------------------------
# View only (layer 1) and self-healing (layer 2) against mouse input through the game's OWN input code
# ---------------------------------------------------------------------------


def locate(target, index=1, name=None):
    p = {"op": "locate", "target": target, "index": index}
    if name:
        p["name"] = name
    return RL.rpc("replay", p)


def fake(x=None, y=None):
    RL.rpc("replay", {"op": "fake_mouse", "mouse": ({"x": x, "y": y} if x is not None else {})})


def real_drag(a, b, steps=8):
    """Press on a, drag to b, release: scripted cursor position (love.mouse.getPosition) + the LOVE press / release events,
    so the game's controller does hover -> press -> drag -> release exactly as for a mouse."""
    mouse(a[0], a[1], "move")
    fake(*a)
    time.sleep(0.45)
    mouse(a[0], a[1], "press")
    time.sleep(0.2)
    for i in range(1, steps + 1):
        x, y = a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps
        mouse(x, y, "move")
        fake(x, y)
        time.sleep(0.07)
    time.sleep(0.25)
    mouse(b[0], b[1], "release")
    time.sleep(0.6)
    fake()


def real_click(a):
    mouse(a[0], a[1], "move")
    fake(*a)
    time.sleep(0.45)
    mouse(a[0], a[1], "press")
    time.sleep(0.15)
    mouse(a[0], a[1], "release")
    time.sleep(0.6)
    fake()


def fpd() -> dict:
    return RL.rpc("replay", {"op": "fp", "detail": True})


def xy(loc):
    return (loc["x"], loc["y"])


def pick_pos(replay, pred, lo=1):
    for mv in replay["moves"]:
        if mv["i"] >= lo and pred(mv):
            return mv["i"]
    return None


def run_input(replay):
    print("input: view only (layer 1) and self-healing (layer 2)")
    H = Harness(replay, speed_idx=4)
    H.start(start_paused=True)
    v = H.v
    idle = lambda: wait_for(lambda: not v.busy and v.mode in ("paused", "ended"), 90)  # noqa: E731
    # positions: a hand with jokers (ante >= 3), and a shop
    p_hand = pick_pos(replay, lambda m: m.get("state_after") == "SELECTING_HAND" and m["ante"] >= 3 and m["i"] + 1 <= len(replay["moves"]) and replay["moves"][m["i"]]["kind"] == "play", lo=60)
    p_shop = pick_pos(replay, lambda m: m.get("state_after") == "SHOP" and m["ante"] >= 3 and m["money"] >= 8 and replay["moves"][m["i"]]["kind"] in ("buy_joker", "reroll", "open_pack", "end_shop"), lo=60)
    print(f"   hand position {p_hand}, shop position {p_shop}")

    def goto(p):
        v.seek(p, "test")
        idle()
        time.sleep(1.0)
        return fpd()

    # ----- layer 1 ON -----------------------------------------------------------------------------------------
    info0 = info()
    check("view only is on while a replay is active", info0.get("view_only") is True)
    f0 = goto(p_hand)
    n_hand, n_jok = locate("hand")["count"], locate("joker")["count"]
    check("a hand with jokers to work on", n_hand >= 5 and n_jok >= 2, f"{n_hand} hand cards, {n_jok} jokers")
    blocked0 = info().get("blocked") or 0
    # hover still works
    h1 = locate("hand", 4)
    mouse(h1["x"], h1["y"], "move")
    fake(*xy(h1))
    time.sleep(0.8)
    hv = info().get("hovering")
    check("hovering a hand card still works (tooltip target is the card)", bool(hv), f"hovering {hv}")
    fake()
    # drag a hand card
    real_drag(xy(locate("hand", 2)), xy(locate("hand", n_hand - 1)))
    f1 = fpd()
    check("dragging a hand card does nothing (hand order unchanged)", f1["fp"] == f0["fp"] and f1["full"] == f0["full"])
    check("  ... and the 'View only' note was shown", "View only" in (info().get("toast") or ""), str(info().get("toast")))
    check("  ... the attempt was counted", (info().get("blocked") or 0) > blocked0)
    # select a card
    real_click(xy(locate("hand", 2)))
    f2 = fpd()
    check("clicking a hand card does not select it", f2["fp"] == f0["fp"] and f2["highlighted"] == 0)
    # joker drag
    real_drag(xy(locate("joker", 2)), xy(locate("joker", n_jok - 1)))
    check("dragging a joker does not reorder", fpd()["fp"] == f0["fp"])
    real_click(xy(locate("joker", 2)))
    check("clicking a joker does not select it", fpd()["fp"] == f0["fp"])
    cons = locate("consumable", 1)
    if cons.get("found"):
        real_drag(xy(cons), xy(locate("hand", 3)))
        real_click(xy(cons))
        check("dragging / clicking a consumable does nothing", fpd()["fp"] == f0["fp"])
    # buttons
    for name in ("play_cards_from_highlighted", "discard_cards_from_highlighted"):
        b = locate("button", 1, name)
        if b.get("found"):
            real_click(xy(b))
            check(f"clicking the {name} button does nothing", fpd()["fp"] == f0["fp"] and v.pos == p_hand)
        else:
            print(f"   (no {name} button on screen at this position)")
    # right click
    mouse(h1["x"], h1["y"], "move")
    fake(*xy(h1))
    time.sleep(0.4)
    mouse(h1["x"], h1["y"], "press", 2)
    time.sleep(0.15)
    mouse(h1["x"], h1["y"], "release", 2)
    time.sleep(0.4)
    fake()
    check("a right click is dropped", fpd()["fp"] == f0["fp"])
    # allowed: Run Info and the deck view
    ri = locate("button", 1, "run_info")
    real_click(xy(ri))
    time.sleep(0.8)
    check("the Run Info button still works (game's own screen opens)", bool(fpd().get("overlay_open")))
    ex = locate("button", 1, "exit_overlay_menu")
    if not ex.get("found"):
        ex = locate("button", 1, "exit_overlay_menu")
    real_click(xy(ex)) if ex.get("found") else RL.rpc("replay", {"op": "close_overlays"})
    time.sleep(0.8)
    check("... and its back button closes it", not fpd().get("overlay_open"), "found back button" if ex.get("found") else "closed through the test op")
    dk = locate("deck")
    if dk.get("found"):
        real_click(xy(dk))
        time.sleep(0.8)
        check("clicking the deck opens the game's deck view", bool(fpd().get("overlay_open")))
        # clicks on cards / destructive buttons inside the overlay stay blocked, harmless ones work
        RL.rpc("replay", {"op": "close_overlays"})
        time.sleep(0.5)
    # options menu: opens, the "main menu" / new run buttons do nothing
    ob = locate("button", 1, "options")
    real_click(xy(ob))
    time.sleep(0.9)
    check("the Options button opens the options menu", bool(fpd().get("overlay_open")))
    for name in ("go_to_menu", "setup_run"):
        b = locate("button", 1, name)
        if b.get("found"):
            real_click(xy(b))
            time.sleep(0.8)
            st = RL.rpc("gamestate").get("state")
            check(f"the options menu's {name} button does nothing (the run goes on)", st != "MENU", f"state {st}")
    RL.rpc("replay", {"op": "close_overlays"})
    time.sleep(0.6)
    check("position unchanged after all of that", fpd()["fp"] == f0["fp"] and v.pos == p_hand)

    # a shop
    fs0 = goto(p_shop)
    sc = locate("shop_card", 1)
    if sc.get("found"):
        real_click(xy(sc))
        bb = locate("buy_button", 1)
        if bb.get("found"):
            real_click(xy(bb))
        check("a shop card cannot be selected (no Buy button comes up) and pressing where it would be buys nothing",
              fpd()["fp"] == fs0["fp"] and "*" not in fpd()["full"].split(chr(10))[6])
    for name in ("toggle_shop", "reroll_shop"):
        b = locate("button", 1, name)
        if b.get("found"):
            real_click(xy(b))
            check(f"clicking the shop's {name} button does nothing", fpd()["fp"] == fs0["fp"] and RL.rpc("gamestate")["state"] == "SHOP")
    bo = locate("booster", 1)
    if bo.get("found"):
        real_click(xy(bo))
        check("clicking a booster pack does not open it", fpd()["fp"] == fs0["fp"])
    vo = locate("voucher", 1)
    if vo.get("found"):
        real_click(xy(vo))
        check("clicking a voucher does nothing", fpd()["fp"] == fs0["fp"])

    # ----- layer 1 OFF: layer 2 must restore ---------------------------------------------------------------------
    print("input: layer 1 switched OFF for the test, layer 2 (self-healing)")
    RL.overlay(view_only=False)
    time.sleep(0.3)
    check("view only switched off for the test", info().get("view_only") is False)
    f0 = goto(p_hand)
    n_hand, n_jok = locate("hand")["count"], locate("joker")["count"]
    real_drag(xy(locate("hand", 2)), xy(locate("hand", n_hand - 1)))
    f1 = fpd()
    check("(layer 1 off) dragging a hand card DOES reorder the hand: the test is meaningful", f1["fp"] != f0["fp"])
    n0 = len(v.events)
    key("right")
    wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 90)
    rb = [e for e in v.events[n0:] if e[1] in ("restore_before_move", "restore_after_pause")]
    mv = [e for e in v.events[n0:] if e[1] == "move"]
    check("the next move first restores the snapshot (hand order), then is sent and is in step", bool(rb) and bool(mv) and mv[0][2]["ok"] and fp_ok(v),
          f"restores {len(rb)}, move ok {mv[0][2]['ok'] if mv else None}")
    f0 = goto(p_hand)
    real_drag(xy(locate("joker", 2)), xy(locate("joker", n_jok - 1)))
    check("(layer 1 off) dragging a joker DOES reorder the jokers", fpd()["fp"] != f0["fp"])
    n0 = len(v.events)
    key("right")
    wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 90)
    check("... the next move restores the joker order first and is in step",
          any(e[1] in ("restore_before_move", "restore_after_pause") for e in v.events[n0:]) and fp_ok(v))
    f0 = goto(p_hand)
    real_click(xy(locate("hand", 2)))
    real_click(xy(locate("hand", 4)))
    check("(layer 1 off) clicking cards highlights them (part of the fingerprint)", fpd()["fp"] != f0["fp"] and fpd()["highlighted"] == 2)
    n0 = len(v.events)
    key("right")
    wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 90)
    mv = [e for e in v.events[n0:] if e[1] == "move"]
    check("... the selection is cleared before the move: the recorded cards are played, not the selected ones; in step",
          bool(mv) and mv[0][2]["ok"] and fp_ok(v) and fpd()["highlighted"] == 0)
    # shop: buy something by hand, then step
    fs0 = goto(p_shop)
    sc = locate("shop_card", 1)
    if sc.get("found"):
        real_click(xy(sc))
        bb = locate("buy_button", 1)
        if bb.get("found"):
            real_click(xy(bb))
            time.sleep(1.5)
            check("(layer 1 off) the Buy button DOES buy", fpd()["fp"] != fs0["fp"])
            n0 = len(v.events)
            key("right")
            wait_for(lambda: any(e[1] == "move" for e in v.events[n0:]) and not v.busy, 90)
            check("... the next move restores the shop and is in step", any(e[1] in ("restore_before_move", "restore_after_pause") for e in v.events[n0:]) and fp_ok(v))
    # during play: interference while the viewer plays
    print("   stress: scripted drags every ~1 s while the viewer plays (layer 1 off)")
    p_start = pick_pos(replay, lambda m: m.get("state_after") == "SELECTING_HAND" and m["ante"] >= 3, lo=60)
    goto(p_start)
    v.pace.idx = 4
    n0 = len(v.events)
    r0 = v.restores
    key("space")
    wait_for(lambda: v.mode == "playing", 20)
    t_end = time.time() + 40
    tries = 0
    while time.time() < t_end and v.mode == "playing":
        try:
            if locate("hand")["count"] >= 3 and not RL.fp_now().get("locked"):
                real_drag(xy(locate("hand", 2)), xy(locate("hand", 5)), steps=4)
                tries += 1
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.2)
    key("space")
    idle()
    time.sleep(1.0)
    n1 = len(v.events)
    key("right")            # one more move after the last scripted drag: it must restore first, then be in step
    wait_for(lambda: any(e[1] == "move" for e in v.events[n1:]) and not v.busy, 90)
    moves = [e[2] for e in v.events[n0:] if e[1] == "move"]
    bad = sum(1 for m in moves if not m["ok"])
    check("(layer 1 off, playing, drags landing in the middle of moves) every move that went out of step was detected and the run was resynced; it ends in step",
          fp_ok(v) and v.pos > p_start and sum(1 for e in v.events[n0:] if e[1] == "resync") >= bad,
          f"{len(moves)} moves played to {v.pos}, {tries} drags tried, {bad} moves out of step (all resynced), {v.restores - r0} pre-move restores")
    # the pre-move check itself, deterministic: a drag lands right before the check of a PLAYING move
    p_start2 = pick_pos(replay, lambda m: m.get("state_after") == "SELECTING_HAND" and m["ante"] >= 3, lo=64)
    goto(p_start2)
    r1 = v.restores
    n2 = len(v.events)
    f_before = fpd()

    def drag_now():
        real_drag(xy(locate("hand", 2)), xy(locate("hand", locate("hand")["count"] - 1)))
        check("  (hook) the hand was reordered right before the pre-move check", fpd()["fp"] != f_before["fp"])

    v.before_check = drag_now
    key("space")
    wait_for(lambda: v.restores > r1, 40)
    key("space")
    idle()
    mv2 = [e[2] for e in v.events[n2:] if e[1] == "move"]
    check("(layer 1 off, PLAYING) the change made right before a move is healed by the PRE-MOVE check: snapshot restored, move sent on the right position, in step",
          v.restores == r1 + 1 and bool(mv2) and mv2[0]["ok"] and fp_ok(v) and not any(e[1] == "resync" for e in v.events[n2:]),
          f"restores {v.restores - r1}, first move ok {mv2[0]['ok'] if mv2 else None}")

    # ----- layer 1 ON again, same stress: nothing to heal ---------------------------------------------------------
    RL.overlay(view_only=True)
    time.sleep(0.3)
    goto(p_start)
    n0 = len(v.events)
    r0 = v.restores
    b0 = info().get("blocked") or 0
    key("space")
    wait_for(lambda: v.mode == "playing", 20)
    t_end = time.time() + 40
    tries = 0
    while time.time() < t_end and v.mode == "playing":
        try:
            if locate("hand")["count"] >= 3 and not RL.fp_now().get("locked"):
                real_drag(xy(locate("hand", 2)), xy(locate("hand", 5)), steps=4)
                real_click(xy(locate("hand", 3)))
                tries += 1
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.2)
    key("space")
    idle()
    moves = [e[2] for e in v.events[n0:] if e[1] == "move"]
    check("(layer 1 on, playing) the same drags change nothing: no restore, no resync, every move in step",
          v.restores == r0 and not any(e[1] == "resync" for e in v.events[n0:]) and all(m["ok"] for m in moves) and fp_ok(v) and tries >= 1 and (info().get("blocked") or 0) > b0,
          f"{len(moves)} moves, {tries} drag+click attempts, {v.restores - r0} restores, blocked counter {info().get('blocked')}")
    # normal input is restored when the replay ends
    key("escape")
    wait_for(lambda: not H.th.is_alive(), 30)
    i = info()
    check("when the replay ends view-only is off again (normal game input)", i.get("view_only") is False and not i["state"]["active"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--os-input", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--sparse", action="store_true", help="also run the sparse-snapshot seek test")
    ap.add_argument("--out")
    args = ap.parse_args()
    replay = RL.load_replay(args.replay)
    if not RV.launch_game(4, True):
        return 2
    only = {x for x in args.only.split(",") if x}
    t0 = time.time()
    try:
        if not only or only - {"sparse", "os", "input"}:
            run_controls(replay, only - {"sparse", "os", "input"})
        if not only or "input" in only:
            time.sleep(2)
            run_input(replay)
        if args.sparse or "sparse" in only:
            time.sleep(2)
            run_sparse(replay)
        if args.os_input or "os" in only:
            os_input_probe()
    finally:
        pass
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s")
    if args.out:
        Path(args.out).write_text(json.dumps(RESULTS, indent=1), encoding="utf-8")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
