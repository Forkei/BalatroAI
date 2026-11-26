"""replay_lib.py -- shared pieces of the in-game replay viewer (record: replay_record.py, view: replay_view.py).

No torch / numpy here: this module only needs the standard library, the running game (balatrobot mod with the
`replay` endpoint, harness/mod_patches/) and the replay file.

Contents
--------
* rpc(): JSON-RPC to the game (http.client, long timeouts)
* settle(): wait until the game is idle and the position fingerprint is stable, return the fingerprint
* snapshot save / load (the mod's `save` / `load` endpoints: the game's own save data = an exact position)
* Pace: game speed level -> game's animation speed + the pause between moves
* run_move(): replay the recorded RPC calls of one move on the game
* compute_moments(): the key moments of a run, from its move records only
* load_replay() / save_replay()
"""

from __future__ import annotations

import http.client
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

URL = os.environ.get("BALATROBOT_URL", "http://127.0.0.1:12346")
SCHEMA = "balatro-replay/2"   # 2: the fingerprint covers the ORDER of every card row and the highlighted cards

# action type numbers of the env (watch_play.py): the replay file stores the names
ACTION_KIND = {0: "select", 1: "skip", 2: "play", 3: "discard", 4: "sell_joker", 5: "sell_consumable", 6: "use",
               7: "move_joker", 8: "buy", 9: "buy_use", 10: "reroll", 11: "open_pack", 12: "pick",
               13: "skip_pack", 14: "cash_out", 15: "end_shop"}


class GameError(RuntimeError):
    pass


def rpc(method: str, params: dict | None = None, timeout: float = 180.0):
    u = urlsplit(URL)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        body = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}, "id": 1})
        conn.request("POST", u.path or "/", body=body, headers={"Content-Type": "application/json"})
        out = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    if "error" in out:
        raise GameError(f"{method}: {out['error'].get('message', out['error'])}")
    return out["result"]


def rpc_retry(method, params=None, tries=6, delay=0.6, timeout=180.0):
    """rpc with a retry for the transient 'cannot ... at this time' races of the bridge."""
    for k in range(tries):
        try:
            return rpc(method, params, timeout)
        except GameError as e:
            msg = str(e).lower()
            if k < tries - 1 and ("at this time" in msg or "not ready" in msg or "locked" in msg):
                time.sleep(delay)
                continue
            raise


def server_up() -> bool:
    try:
        return rpc("health", timeout=3.0).get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Overlay / mod helpers
# ---------------------------------------------------------------------------


def overlay(**state):
    return rpc("replay", {"op": "set", "state": state})


def poll():
    r = rpc("replay", {"op": "poll"}, timeout=30.0)
    cmds = r.get("cmds") or []
    if isinstance(cmds, dict):
        cmds = list(cmds.values())
    return cmds, r


def fp_now() -> dict:
    return rpc("replay", {"op": "fp"}, timeout=30.0)


def settle(min_wait: float = 0.25, timeout: float = 10.0, stable: int = 2, poll_s: float = 0.12) -> dict:
    """Wait until no blocking event is pending, the state is complete, the controller is free and the position
    fingerprint has been the same for `stable` consecutive reads. Returns the last fingerprint (with
    `unsettled` = True if the timeout hit)."""
    t0 = time.time()
    last, n, f = None, 0, {}
    while time.time() - t0 < timeout:
        f = fp_now()
        if f.get("state") == "GAME_OVER":
            f["unsettled"] = False
            time.sleep(0.4)
            return f
        ok = bool(f.get("ok")) and f.get("pending", 1) == 0 and f.get("state_complete") and not f.get("locked")
        if ok and f.get("fp") == last:
            n += 1
        else:
            n = 0
        last = f.get("fp") if ok else None
        if n >= stable and time.time() - t0 >= min_wait:
            f["unsettled"] = False
            return f
        time.sleep(poll_s)
    f["unsettled"] = True
    return f


def set_speed(gamespeed: float, uncapped: bool = False, animation_fps: float | None = None):
    p = {"op": "speed", "gamespeed": float(gamespeed), "fps_cap": 0 if uncapped else 60}
    if animation_fps is not None:
        p["animation_fps"] = float(animation_fps)
    return rpc("replay", p, timeout=30.0)


# ---------------------------------------------------------------------------
# Snapshots (exact positions)
# ---------------------------------------------------------------------------

# GAME_OVER is saved by the mod but a `load` of it never answers (no done-condition in load.lua): no snapshot there, the
# viewer reaches the last position by playing the last move from the snapshot before it
SAVABLE = {"SELECTING_HAND", "HAND_PLAYED", "DRAW_TO_HAND", "SHOP", "PLAY_TAROT", "BLIND_SELECT",
           "ROUND_EVAL", "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK", "STANDARD_PACK", "BUFFOON_PACK", "NEW_ROUND",
           "SMODS_BOOSTER_OPENED"}


def save_snapshot(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rpc("save", {"path": str(path)}, timeout=60.0)
        return path.exists() and path.stat().st_size > 0
    except GameError:
        return False


def load_snapshot(path: Path, timeout: float = 30.0) -> float:
    """Load a snapshot (the game's own save data) and return the seconds it took until the position was settled."""
    t0 = time.time()
    rpc("load", {"path": str(path)}, timeout=timeout)
    return time.time() - t0


# ---------------------------------------------------------------------------
# Pace: viewer speed level -> game speed and pauses
# ---------------------------------------------------------------------------

SPEEDS = [0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0]
DEFAULT_SPEED_IDX = 2          # x1.5 : game animation speed 1.5, between 1 and 2


def speed_label(level: float) -> str:
    return f"x{level:g}"


class Pace:
    """One place that turns the viewer's speed level into the game's animation speed and the pauses between moves."""

    def __init__(self, idx: int = DEFAULT_SPEED_IDX):
        self.idx = idx
        self.applied = None

    @property
    def level(self) -> float:
        return SPEEDS[self.idx]

    def faster(self):
        self.idx = min(len(SPEEDS) - 1, self.idx + 1)

    def slower(self):
        self.idx = max(0, self.idx - 1)

    def gamespeed(self) -> float:
        return self.level

    def announce_s(self) -> float:
        """Seconds the move is shown in words before it is executed."""
        return min(2.0, 1.1 / self.level) if self.level < 8 else 0.0

    def after_s(self) -> float:
        return min(1.5, 0.8 / self.level) if self.level < 8 else 0.0

    def apply(self, force: bool = False, uncapped: bool = False, level: float | None = None):
        gs = level if level is not None else self.gamespeed()
        key = (gs, uncapped)
        if force or self.applied != key:
            set_speed(gs, uncapped=uncapped or gs >= 8)
            self.applied = key


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------


def payout_wait(expected: float | None, timeout: float, gs: float):
    """The cash_out race of the bridge: cash_out pays what G.GAME.current_round.dollars holds at the call, and the
    round-eval rows assign it asynchronously. Wait for the recorded payout (or, without one, for a value that has
    been stable for a while)."""
    t0 = time.time()
    prev, same = None, 0
    while time.time() - t0 < timeout:
        d = ((rpc("gamestate").get("round") or {}).get("dollars"))
        if expected is not None and d == expected:
            return d
        same = same + 1 if d == prev else 0
        prev = d
        if expected is None and same >= 6:
            return d
        time.sleep(0.2)
    return prev


def run_move(mv: dict, gs: float, fast: bool = False) -> dict:
    """Replay the recorded RPC calls of one move. Returns the settled fingerprint afterwards (fast: lighter settle for
    the silent fast-forward and the director's routine moves)."""
    kind = mv["kind"]
    if kind == "cash_out":
        payout_wait(mv.get("payout"), timeout=max(8.0, 24.0 / max(gs, 0.5)), gs=gs)
        time.sleep(0.15 if fast else 0.3)
    for method, params in mv["rpc"]:
        rpc_retry(method, params)
        if method == "rearrange":
            time.sleep(0.2 / max(1.0, gs / 2))
    if kind == "buy_use":
        time.sleep(0.3)
    if kind == "skip":
        time.sleep(max(1.2, 4.0 * 4.0 / max(gs, 1.0) / 2))
    if fast:
        return settle(min_wait=0.05, timeout=20.0, stable=1, poll_s=0.06)
    return settle(min_wait=0.2, timeout=20.0)


# ---------------------------------------------------------------------------
# Replay file
# ---------------------------------------------------------------------------


def load_replay(d: Path) -> dict:
    d = Path(d)
    f = d / "replay.json" if d.is_dir() else d
    with open(f, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("schema") != SCHEMA:
        raise SystemExit(f"{f}: schema {r.get('schema')!r}, expected {SCHEMA!r}")
    r["_dir"] = str(f.parent)
    return r


def save_replay(d: Path, r: dict):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    r = {k: v for k, v in r.items() if not k.startswith("_")}
    tmp = d / "replay.json.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(r, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, d / "replay.json")


def snap_path(r: dict, k: int) -> Path | None:
    s = (r.get("snapshots") or {}).get(str(k))
    return (Path(r["_dir"]) / s) if s else None


def snapshot_indices(r: dict) -> list[int]:
    return sorted(int(k) for k in (r.get("snapshots") or {}))


# ---------------------------------------------------------------------------
# Key moments (computed from the move records only)
# ---------------------------------------------------------------------------


def _money(x) -> str:
    return f"{int(x):,}"


def compute_moments(moves: list[dict], header: dict) -> list[dict]:
    """Each moment: m = position (number of moves played when it is on screen), k = kind, l = label, major = shown
    in the director's cut with a pause. Kinds: blind_start, blind_clear, boss, joker_buy, joker_sell, voucher, skip,
    big_hand, value_up, value_down, close_call, win, loss."""
    out: list[dict] = []
    N = len(moves)
    plays = []
    for mv in moves:
        i = mv["i"]
        ev = mv.get("ev") or {}
        t = ev.get("t")
        if t == "blind_start":
            if ev.get("boss"):
                out.append({"m": i, "k": "boss", "major": True,
                            "l": f"Boss blind: {ev['name']} (ante {mv['ante']}, needs {_money(ev['req'])})"})
            else:
                out.append({"m": i, "k": "blind_start", "major": False,
                            "l": f"{ev['name']} starts (ante {mv['ante']}, needs {_money(ev['req'])})"})
        elif t == "skip":
            out.append({"m": i, "k": "skip", "major": False, "l": f"Skips the {ev['name']} for the {ev.get('tag', '?')}"})
        elif t == "joker_buy":
            how = "Buys" if ev.get("src") == "shop" else "Takes"
            tail = f" (${ev['cost']})" if ev.get("src") == "shop" else " from a pack"
            out.append({"m": i, "k": "joker_buy", "major": False, "l": f"{how} {ev['name']}{tail}"})
        elif t == "joker_sell":
            out.append({"m": i, "k": "joker_sell", "major": False, "l": f"Sells {ev['name']} (+${ev.get('gain', 0)})"})
        elif t == "voucher":
            out.append({"m": i, "k": "voucher", "major": True, "l": f"Voucher: {ev['name']} (${ev.get('cost', 0)})"})
        if mv["kind"] == "play" and mv.get("play"):
            p = mv["play"]
            plays.append((p["score"], i, p["hand"], mv))
            if mv.get("cleared"):
                blind = mv.get("blind") or "blind"
                boss = bool(mv.get("boss"))
                if boss:
                    out.append({"m": i, "k": "blind_clear", "major": True,
                                "l": f"Boss cleared: {blind} ({_money(mv['score_after'])} / {_money(mv['req'])})"})
                else:
                    out.append({"m": i, "k": "blind_clear", "major": False,
                                "l": f"{blind} cleared ({_money(mv['score_after'])} / {_money(mv['req'])})"})
                if mv.get("hands_left", 9) == 1 and mv.get("hands_total", 2) > 1:
                    out.append({"m": i, "k": "close_call", "major": True,
                                "l": f"Close call: {blind} cleared on the last hand ({_money(mv['score_after'])} / {_money(mv['req'])})"})
    # biggest hands (best six, at least 4 moves apart)
    chosen: list[int] = []
    for score, i, hand, mv in sorted(plays, key=lambda x: -x[0]):
        if len(chosen) >= 6 or score <= 0:
            break
        if any(abs(i - c) < 4 for c in chosen):
            continue
        chosen.append(i)
        out.append({"m": i, "k": "big_hand", "major": len(chosen) <= 3,
                    "l": f"Big hand: {hand} for {_money(score)} (rank {len(chosen)} of the run)"})
    # value estimate: biggest jumps and drops between consecutive decisions
    vals = [mv.get("value") for mv in moves]
    deltas = []
    for j in range(1, N):
        if vals[j] is None or vals[j - 1] is None:
            continue
        deltas.append((vals[j] - vals[j - 1], j))      # position j = after move j (decision j+1 sees it)
    taken: list[int] = []
    for sign, kind, word in ((1, "value_up", "jumps"), (-1, "value_down", "drops")):
        n = 0
        for dv, j in sorted(deltas, key=lambda x: -sign * x[0]):
            if sign * dv < 0.25 or n >= 4:
                break
            if any(abs(j - c) < 6 for c in taken):
                continue
            taken.append(j)
            n += 1
            prev_words = moves[j - 1]["words"]
            out.append({"m": j, "k": kind, "major": False,
                        "l": f"AI value estimate {word} {vals[j - 1]:.2f} -> {vals[j]:.2f} after: {prev_words}"})
    # the end
    res = header.get("result") or {}
    if N:
        last = moves[-1]
        if res.get("outcome") == "WON":
            out.append({"m": N, "k": "win", "major": True,
                        "l": f"WIN: the ante {last['ante']} boss is cleared after {N} moves"})
        else:
            out.append({"m": N, "k": "loss", "major": True,
                        "l": f"Run lost at ante {last['ante']} to {last.get('blind') or 'the blind'} after {N} moves"})
    out.sort(key=lambda x: (x["m"], {"boss": 0, "blind_start": 1}.get(x["k"], 2)))
    return out


def ante_bands(moves: list[dict], start_ante: int = 1) -> list[dict]:
    """Positions p (moves played) where each ante is on screen: [s, e] (e = start of the next ante)."""
    bands: list[dict] = []
    cur_a, s = start_ante, 0
    for mv in moves:
        a = mv.get("ante_after", cur_a)
        if a != cur_a:
            bands.append({"a": cur_a, "s": s, "e": mv["i"]})
            cur_a, s = a, mv["i"]
    if len(moves) > s:
        bands.append({"a": cur_a, "s": s, "e": len(moves)})
    return bands


def timeline_payload(r: dict) -> dict:
    moves = r["moves"]
    vals = [round(float(mv["value"]), 3) if mv.get("value") is not None else 0.0 for mv in moves]
    return {
        "ante": [{"a": b["a"], "s": b["s"], "e": b["e"], "label": f"ANTE {b['a']}"} for b in r["ante_bands"]],
        "marks": [{"m": x["m"], "k": x["k"], "l": x["l"]} for x in r["moments"]],
        "vals": vals,
    }


# ---------------------------------------------------------------------------
# Highlights: which moments of a run make the short cut (replay_view.py --highlights)
# ---------------------------------------------------------------------------


def select_highlights(r: dict, hold: float = 1.2, end_hold: float = 4.0) -> list[dict]:
    """The moments of the highlights cut, as a readable list. Each: m (position the moment is on screen at), caption (the
    one line in the top strip), pre (moves shown before it so that the situation is readable), hold (seconds held on it).

      1. the first SHOP decision of the run (the first move made in a shop)
      2. and 3. the two joker purchases that go with the largest rise of the AI's value estimate (>= 40 moves apart)
      4. a CLOSE CALL (a blind cleared on the last hand; the one at the highest ante), else the biggest hand
      5. the start of the FINAL BOSS (the last boss blind that starts)
      6. the winning (or losing) hand, and the end screen held for end_hold seconds
    Moments closer than 6 moves to a stronger one are dropped. `--moments 12,57,140` replaces the whole list."""
    mv = r["moves"]
    N = len(mv)
    marks = r["moments"]
    out: list[dict] = []

    def add(m, caption, pre=2, h=hold):
        out.append({"m": int(m), "caption": caption, "pre": pre, "hold": h})

    # 1. first shop decision
    for x in mv:
        if x["state"] == "SHOP":
            add(x["i"], f"First shop decision of the run: {x['words']}", pre=1)
            break
    # 2. + 3. joker purchases with the largest rise of the value estimate
    rises = []
    for k in marks:
        if k["k"] == "joker_buy" and 1 <= k["m"] < N:
            v0, v1 = mv[k["m"] - 1].get("value"), mv[k["m"]].get("value")
            if v0 is not None and v1 is not None:
                rises.append((v1 - v0, k, v0, v1))
    chosen: list[int] = [o["m"] for o in out]
    n = 0
    for rise, k, v0, v1 in sorted(rises, key=lambda x: -x[0]):
        if n >= 2 or rise <= 0.0:
            break
        if all(abs(k["m"] - c) >= 40 for c in chosen):
            add(k["m"], f"{k['l']}: the AI's value estimate rises {v0:.2f} -> {v1:.2f}", pre=1)
            chosen.append(k["m"])
            n += 1
    # 4. a close call, else the biggest hand
    cc = [k for k in marks if k["k"] == "close_call"]
    if cc:
        k = max(cc, key=lambda x: x["m"])
        add(k["m"], k["l"], pre=1)
    else:
        bh = [k for k in marks if k["k"] == "big_hand"]
        if bh:
            k = bh[0]
            add(k["m"], k["l"], pre=1)
    # 5. the final boss
    bosses = [k for k in marks if k["k"] == "boss"]
    if bosses:
        add(bosses[-1]["m"], bosses[-1]["l"], pre=1, h=hold + 1.0)
    # 6. the end
    end = [k for k in marks if k["k"] in ("win", "loss")]
    add(N, end[-1]["l"] if end else f"The run ends after {N} moves", pre=1, h=end_hold)
    out.sort(key=lambda o: o["m"])
    final: list[dict] = []
    for o in out:
        if final and o["m"] - final[-1]["m"] < 6 and o["m"] != N:
            continue
        if final and o["m"] == N and N - final[-1]["m"] < 3:
            final.pop()
        final.append(o)
    return final


def moments_from_list(r: dict, positions: list[int], hold: float = 2.5, end_hold: float = 4.0) -> list[dict]:
    label = {}
    for k in r["moments"]:
        if k.get("major") or k["m"] not in label:
            label[k["m"]] = k["l"]
    N = len(r["moves"])
    return [{"m": p, "caption": label.get(p, f"Move {p}"), "pre": 2, "hold": end_hold if p == N else hold}
            for p in positions]


def recompute(d: Path):
    """Recompute moments and ante bands of a replay directory from its move records (after a change in this file)."""
    r = load_replay(d)
    r["moments"] = compute_moments(r["moves"], r["header"])
    r["ante_bands"] = ante_bands(r["moves"])
    save_replay(Path(d), r)
    return r


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "recompute":
        rr = recompute(Path(sys.argv[2]))
        print(len(rr["moments"]), "moments,", len(rr["ante_bands"]), "ante bands")
