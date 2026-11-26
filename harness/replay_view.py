"""replay_view.py -- play a recorded run back INSIDE the real Balatro with an overlay and controls.

    python harness/replay_view.py REPLAY_DIR [--director] [--record OUT.mp4] [--paused] [--speed 1.5]

The game renders everything; the mod adds a top strip (move in words, move number, the AI's value estimate), a bottom
timeline (ante bands, key moments, the playhead) and reads the keys / mouse (harness/mod_patches/replay_view.lua).
This controller loads the run on the right profile, replays the RECORDED bridge calls move by move, pushes the overlay
state and executes the commands the viewer queued:

    Space  pause / play         Right  one move forward      Left  one move back
    Up/Down  speed (x0.5 .. x16: the game's animation speed AND the pause between moves)
    . or ]  next key moment     , or [  previous key moment  Home / End  start / end of the run
    click or drag on the timeline  jump there               H  hide / show the overlay   K  hide / show the key help
    Esc  leave the replay (back to the main menu)

While paused you may open the game's own screens (deck view, run info): on resume the controller compares the game with
the recorded fingerprint and restores the position from its snapshot if you changed anything.

--director plays without input: fast through routine moves, normal speed with a short hold at the key moments.
--record  captures the game window with ffmpeg (gdigrab) and stops a few seconds after the end screen appears.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

import replay_lib as RL  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def free_mem_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def launch_game(gamespeed: float = 4, mute: bool = True) -> bool:
    """Start the game with the balatrobot mod unless it already answers (same as watch_play.launch_game)."""
    if RL.server_up():
        return True
    if free_mem_gb() < 2.0:
        print("less than 2 GB of memory free: not starting the game")
        return False
    uvx = shutil.which("uvx") or str(Path.home() / "miniconda3" / "Scripts" / "uvx.exe")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    print("starting Balatro with the balatrobot mod ...", flush=True)
    subprocess.Popen([uvx, "balatrobot@1.5.2", "serve", "--gamespeed", str(int(gamespeed)), *(["--no-audio"] if mute else []),
                      "--logs-path", str(ROOT / "harness" / "logs")],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True)
    for _ in range(90):
        time.sleep(2)
        if RL.server_up():
            time.sleep(2)
            return True
    print("the game did not answer within 3 minutes (is Steam running?)")
    return False


def _game_hwnd():
    return ctypes.windll.user32.FindWindowW(None, "Balatro")


def focus_game(topmost: bool = False) -> bool:
    """Restore the game window if it was minimized (a fullscreen window of another program in front of it makes the game
    stop drawing and a screen capture freeze) and bring it to the front; topmost keeps it above other windows while a
    video is recorded. Returns True if the game window was in front afterwards."""
    try:
        u = ctypes.windll.user32
        h = _game_hwnd()
        if not h:
            return False
        if u.IsIconic(h):
            u.ShowWindow(h, 9)                       # SW_RESTORE
        if topmost:
            u.SetWindowPos(h, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)   # HWND_TOPMOST, NOMOVE | NOSIZE | SHOWWINDOW
        fg = u.GetForegroundWindow()
        if fg != h:
            k = ctypes.windll.kernel32
            t_fg = u.GetWindowThreadProcessId(fg, None)
            t_me = k.GetCurrentThreadId()
            u.AttachThreadInput(t_me, t_fg, True)    # lets SetForegroundWindow through
            u.SetForegroundWindow(h)
            u.AttachThreadInput(t_me, t_fg, False)
        return u.GetForegroundWindow() == h
    except Exception:  # noqa: BLE001
        return False


def release_topmost():
    try:
        h = _game_hwnd()
        if h:
            ctypes.windll.user32.SetWindowPos(h, -2, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)   # HWND_NOTOPMOST
    except Exception:  # noqa: BLE001
        pass


class Quit(Exception):
    pass


class Viewer:
    def __init__(self, replay: dict, director: bool = False, speed_idx: int = RL.DEFAULT_SPEED_IDX,
                 log=print):
        self.r = replay
        self.moves = replay["moves"]
        self.N = len(self.moves)
        self.fps = [replay["start"]["fp"]] + [mv.get("fp") for mv in self.moves]
        self.snaps = RL.snapshot_indices(replay)
        self.pos = 0
        self.mode = "paused"
        self.pace = RL.Pace(speed_idx)
        self.director = director
        self.log = log
        self.events: list[tuple] = []        # (time, what, detail) -- the self-test reads this
        self.seek_log: list[dict] = []
        self.resyncs = 0
        self.restores = 0
        self.caption = None
        self.before_check = None
        self.deferred: list[dict] = []
        self.busy = False
        self.moment_pos = sorted({m["m"] for m in replay["moments"]})
        self.major_pos = sorted({m["m"] for m in replay["moments"] if m.get("major")})
        self.label_at: dict[int, str] = {}
        for m in replay["moments"]:
            if m.get("major") or m["m"] not in self.label_at:
                self.label_at[m["m"]] = m["l"]
        self.resume_mode = "playing"
        self.stop = False
        self.ready = False

    # ------------------------------------------------------------------ overlay
    def ev(self, what, detail=None):
        self.events.append((time.time(), what, detail))

    def cur_payload(self, k: int) -> dict:
        if k <= 0:
            h = self.r["header"]
            return {"n": 0, "words": f"The run starts: seed {h['seed']}, {h['deck'].title()} deck, {h['stake'].title()} stake",
                    "value": self.moves[0].get("value") if self.moves else None}
        mv = self.moves[k - 1]
        words = mv["words"] + (f"   =   {mv['result']}" if mv.get("result") else "")
        if self.caption:
            words = self.caption
        return {"n": k, "words": words, "value": mv.get("value")}

    def push(self, toast: str | None = None, kind: str = "info", ttl: float = 2.5, **extra):
        st = dict(active=True, mode=self.mode, speed=RL.speed_label(self.pace.level), pos=self.pos, total=self.N,
                  cur=self.cur_payload(self.pos))
        st.update(extra)
        if toast:
            st["toast"] = {"text": toast, "kind": kind, "ttl": ttl}
        try:
            RL.overlay(**st)
        except Exception as e:  # noqa: BLE001
            self.log(f"overlay push failed: {e}")

    def set_mode(self, mode: str, **kw):
        self.mode = mode
        self.push(**kw)

    # ------------------------------------------------------------------ commands
    def pump(self, defer: bool = False):
        """Poll the viewer's keys / mouse (queued by the mod) and execute them. Called from inside a move (defer=True,
        while waiting) only Space, speed and Esc act at once; the rest waits until the move is over, so a command never
        runs on top of another one."""
        cmds, _ = RL.poll()
        self.deferred.extend(cmds)
        keep = []
        while self.deferred:
            c = self.deferred.pop(0)
            if defer and c.get("cmd") not in ("toggle_pause", "speed", "quit"):
                keep.append(c)
                continue
            self.handle(c)
        self.deferred = keep

    def handle(self, c: dict):
        cmd = c.get("cmd")
        self.ev("cmd", c)
        if self.director and cmd != "quit":
            return
        if cmd == "toggle_pause":
            if self.mode == "playing":
                self.set_mode("paused")
            elif self.mode in ("paused", "ended"):
                if not self.busy:
                    if self.pos >= self.N:
                        self.seek(0, "restart")
                    self.resume_check()
                self.set_mode("playing")
        elif cmd == "step":
            self.step(int(c.get("dir", 1)))
        elif cmd == "speed":
            (self.pace.faster if c.get("dir", 1) > 0 else self.pace.slower)()
            self.pace.apply()
            self.push(toast=f"Speed {RL.speed_label(self.pace.level)}", ttl=1.2)
        elif cmd == "moment":
            self.moment(int(c.get("dir", 1)))
        elif cmd == "seek":
            self.seek(int(c.get("move", 0)), c.get("via", "key"))
        elif cmd == "seek_end":
            self.seek(self.N, "key")
        elif cmd == "quit":
            raise Quit()

    def step(self, d: int):
        if self.mode == "playing":
            self.mode = "paused"
        if d > 0:
            if self.pos >= self.N:
                self.push(toast="End of the run", ttl=1.5)
                return
            self.resume_check()
            self.play_next(announce=True, stay=True)
        else:
            if self.pos <= 0:
                self.push(toast="Start of the run", ttl=1.5)
                return
            self.seek(self.pos - 1, "step back")

    def moment(self, d: int):
        if d > 0:
            nxt = [m for m in self.moment_pos if m > self.pos]
            target = nxt[0] if nxt else None
        else:
            prv = [m for m in self.moment_pos if m < self.pos]
            target = prv[-1] if prv else None
        if target is None:
            self.push(toast="No further key moment in that direction", ttl=1.5)
            return
        self.seek(target, "moment")

    def matches(self, k: int, f: dict) -> bool:
        """Does the game (fingerprint f) show position k? The win screen never reports idle: its recorded fingerprint is
        that of its snapshot (fp_note), so the live game is compared on the screen state only."""
        if f.get("fp") == self.fps[k]:
            return True
        mv = self.moves[k - 1] if k >= 1 else None
        return bool(mv and mv.get("fp_note") and f.get("state") == mv.get("fp_state") and f.get("unsettled"))

    # ------------------------------------------------------------------ position checks
    def position_ok(self, f: dict | None = None) -> bool:
        f = f or RL.settle(min_wait=0.1, timeout=6.0)
        exp = self.fps[self.pos]
        return bool(f.get("ok")) and self.matches(self.pos, f) and not f.get("overlay_open") and not f.get("highlighted")

    def resume_check(self):
        """Before the viewer moves the game on: did the user use the game's own screens or change the position?"""
        try:
            info = RL.rpc("replay", {"op": "close_overlays"})
            f = RL.settle(min_wait=0.15, timeout=6.0)
            if info.get("closed") or not self.position_ok(f):
                if not self.matches(self.pos, f):
                    self.log(f"position changed while paused (move {self.pos}): restoring from its snapshot")
                    self.ev("restore_after_pause", self.pos)
                    self.restore(self.pos, "position changed while paused: restored")
        except Exception as e:  # noqa: BLE001
            self.log(f"resume_check: {e}")

    # ------------------------------------------------------------------ moving the game
    def snapshot_for(self, k: int, direction: str = "le") -> int | None:
        if direction == "le":
            c = [s for s in self.snaps if s <= k]
            return c[-1] if c else None
        c = [s for s in self.snaps if s >= k]
        return c[0] if c else None

    def load_snap(self, j: int) -> float:
        p = RL.snap_path(self.r, j)
        t = RL.load_snapshot(p)
        return t

    def ensure(self, k_prev: int) -> bool:
        """SELF-HEALING, before EVERY recorded move: is the game on position k_prev (the position this move expects: card
        order of the hand, joker and consumable order, highlighted cards, all of it in the fingerprint)? If not (the person
        dragged a card, selected something, used a screen ...) the snapshot of that position is restored, with the small
        'restored' note, BEFORE the move is sent. Returns True if a restore happened."""
        try:
            if self.before_check:                       # test hook: change the game right before the check
                cb, self.before_check = self.before_check, None
                cb()
            f = RL.fp_now()
            if f.get("overlay_open"):
                RL.rpc("replay", {"op": "close_overlays"})
                f = RL.settle(min_wait=0.05, timeout=6.0, stable=1, poll_s=0.05)
            elif (not f.get("ok") or f.get("pending") or not f.get("state_complete") or f.get("locked")) and f.get("state") != "GAME_OVER":
                f = RL.settle(min_wait=0.05, timeout=8.0, stable=1, poll_s=0.05)
            if self.matches(k_prev, f):
                return False
            self.log(f"position {k_prev} was changed before move {k_prev + 1}: restoring from its snapshot "
                     f"(game {f.get('main')})")
            self.ev("restore_before_move", {"k": k_prev + 1})
            self.restores += 1
            self.restore(k_prev, "restored (the game had been changed)")
            return True
        except RL.GameError as e:
            self.log(f"ensure: {e}")
            return False

    def exec_move(self, k: int, gs: float, fast: bool = False, check: bool = True) -> dict:
        if check:
            self.ensure(k - 1)
        return RL.run_move(self.moves[k - 1], gs, fast=fast)

    def play_next(self, announce: bool = True, stay: bool = False):
        self.busy = True
        try:
            self._play_next(announce, stay)
        finally:
            self.busy = False

    def _play_next(self, announce: bool, stay: bool):
        k = self.pos + 1
        mv = self.moves[k - 1]
        self.pos = k
        self.push()
        if announce:
            self.wait(self.pace.announce_s())
        self.pace.apply()
        t0 = time.time()
        try:
            f = self.exec_move(k, self.pace.gamespeed())
            self.pos = k                       # (a pre-move restore moves self.pos to k-1)
            ok = self.matches(k, f)
            if not ok:
                f = RL.settle(min_wait=0.4, timeout=10.0)
                ok = self.matches(k, f)
        except RL.GameError as e:
            self.log(f"move {k}: the game refused: {e}")
            ok = False
        self.ev("move", {"k": k, "ok": ok, "s": round(time.time() - t0, 2)})
        if not ok:
            try:
                g = RL.fp_now()
                self.log(f"move {k} ({mv['kind']}) differs: game {g.get('main')} | recorded {mv.get('fp_main')}")
            except Exception:  # noqa: BLE001
                pass
            self.resync(k)
        self.push()
        if self.pos >= self.N:
            self.set_mode("ended", toast=self.label_at.get(self.N, "End of the run"), ttl=6.0)
            return
        if not stay:
            self.wait(self.pace.after_s())

    def resync(self, k: int):
        """The game does not match the recording after move k: restore from the next snapshot instead of going on wrong."""
        self.resyncs += 1
        j = self.snapshot_for(k, "ge")
        self.ev("resync", {"k": k, "to": j})
        if j is None:
            self.pos = max(0, k - 1)
            self.set_mode("paused", toast=f"Out of step at move {k} and no snapshot ahead: paused", kind="bad", ttl=6.0)
            return
        self.log(f"!! out of step after move {k}: resynced from the snapshot of move {j}")
        self.set_mode(self.mode, toast=f"resynced (snapshot of move {j})", kind="warn", ttl=3.0)
        RL.set_speed(16, uncapped=True)
        self.load_snap(j)
        RL.settle(min_wait=0.2, timeout=10.0)
        self.pos = j
        self.pace.apply(force=True)

    def restore(self, k: int, why: str):
        j = self.snapshot_for(k, "le")
        RL.set_speed(16, uncapped=True)
        if j is None:
            self.start_game()                # no snapshot at or before k: a new run, played forward
            j = 0
        else:
            self.load_snap(j)
            RL.settle(min_wait=0.2, timeout=10.0)
        self.pos = j
        for kk in range(j + 1, k + 1):
            f = self.exec_move(kk, 16.0, fast=True, check=False)
            self.pos = kk
            if not self.matches(kk, f):
                self.log(f"restore fast-forward out of step at {kk}")
                break
        self.pace.apply(force=True)
        self.push(toast=why, kind="warn", ttl=3.0)

    def seek(self, target: int, why: str = ""):
        self.busy = True
        try:
            self._seek(target, why)
        finally:
            self.busy = False

    def _seek(self, target: int, why: str = ""):
        target = max(0, min(self.N, int(target)))
        t0 = time.time()
        prev_mode = self.mode
        label = self.label_at.get(target)
        self.mode = "seeking"
        self.push(toast=f"Seeking to move {target}" + (f": {label}" if label else ""), ttl=8.0)
        RL.set_speed(16, uncapped=True)
        used = None
        j = self.snapshot_for(target, "le")
        ff_from = None
        if target >= self.pos and (j is None or j <= self.pos):
            ff_from = self.pos               # nothing better than where we are: play forward silently
            used = "forward"
        elif j is None:
            self.start_game()                # no snapshot before the target: new run, play forward
            ff_from, used = 0, "restart"
        else:
            t1 = time.time()
            self.load_snap(j)
            RL.settle(min_wait=0.15, timeout=10.0)
            self.pos = j
            ff_from = j
            used = f"snapshot {j}"
        n_ff = 0
        for kk in range(ff_from + 1, target + 1):
            try:
                f = self.exec_move(kk, 16.0, fast=True, check=False)
            except RL.GameError:
                f = {}
            self.pos = kk
            n_ff += 1
            if not self.matches(kk, f):
                f = RL.settle(min_wait=0.3, timeout=8.0)
                if not self.matches(kk, f):
                    self.resync(kk)
                    break
        self.pos = min(self.pos, self.N)
        f = RL.settle(min_wait=0.1, timeout=8.0)
        ok = self.matches(self.pos, f)
        if not ok:
            self.log(f"seek landed on move {self.pos} but the game differs: game {f.get('main')} | recorded "
                     f"{(self.moves[self.pos - 1].get('fp_main') if self.pos else None)}")
            self.resync(self.pos)
            f = RL.settle(min_wait=0.1, timeout=8.0)
            ok = self.matches(self.pos, f)
        dt = time.time() - t0
        rec = {"target": target, "landed": self.pos, "ok": ok, "via": used, "ff_moves": n_ff, "s": round(dt, 2), "why": why}
        self.seek_log.append(rec)
        self.ev("seek", rec)
        self.pace.apply(force=True)
        self.mode = "ended" if self.pos >= self.N else ("playing" if prev_mode == "playing" else "paused")
        self.push(toast=(f"At move {self.pos}" + (f": {label}" if label else "")), ttl=2.2)

    # ------------------------------------------------------------------ waiting (while still reading the keys)
    def wait(self, seconds: float):
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.pump(defer=True)
            time.sleep(min(0.05, max(0.0, t_end - time.time())))

    # ------------------------------------------------------------------ setup / main loop
    def start_game(self, force_start: bool = True):
        h = self.r["header"]
        prof = RL.rpc("profile", {})
        want = (h.get("profile") or {}).get("slot")
        if want and prof.get("profile") != want:
            self.log(f"switching to profile slot {want}")
            RL.rpc("profile", {"profile": want})
            for _ in range(60):
                time.sleep(0.5)
                try:
                    if RL.rpc("gamestate").get("state") == "MENU":
                        break
                except Exception:  # noqa: BLE001
                    pass
            prof = RL.rpc("profile", {})
        wu = (h.get("profile") or {}).get("jokers_unlocked")
        if wu is not None and prof.get("jokers_unlocked") != wu:
            self.log(f"!! the active profile has {prof.get('jokers_unlocked')} jokers unlocked, the recording was made "
                     f"with {wu}: the shops may differ, expect resyncs")
        if RL.rpc("gamestate").get("state") != "MENU":
            RL.rpc("menu")
            time.sleep(1.0)
        RL.set_speed(8, uncapped=True)
        RL.rpc("start", {"deck": h["deck"], "stake": h["stake"], "seed": h["seed"]})
        f = RL.settle(min_wait=0.5, timeout=20.0)
        if f.get("fp") != self.fps[0]:
            self.log("start position differs from the recording: loading its first snapshot")
            if self.snaps and self.snaps[0] == 0:
                self.load_snap(0)
                RL.settle(min_wait=0.3, timeout=10.0)
        self.pos = 0
        self.pace.apply(force=True)

    def run(self, start_paused: bool = False, start_at: int = 0, exit_at_end: float | None = None):
        self.start_game()
        tl = RL.timeline_payload(self.r)
        RL.overlay(active=True, view_only=True, visible=True, help=True, mode="paused", speed=RL.speed_label(self.pace.level), pos=0,
                   total=self.N, cur=self.cur_payload(0), tl=tl)
        RL.poll()                       # keys pressed before the viewer was ready are not commands
        if start_at:
            self.seek(start_at, "start-at")
        self.set_mode("paused" if start_paused else "playing")
        self.ready = True
        try:
            while not self.stop:
                self.pump()
                if self.mode == "playing":
                    if self.pos >= self.N:
                        self.set_mode("ended", toast=self.label_at.get(self.N, "End of the run"), ttl=6.0)
                        continue
                    self.play_next(announce=True)
                else:
                    if exit_at_end is not None and self.mode == "ended":
                        self.wait(exit_at_end)
                        self.log("end of the run reached: leaving (--exit-at-end)")
                        self.leave()
                        break
                    time.sleep(0.03)
        except Quit:
            self.log("leaving the replay")
            self.leave()

    def leave(self):
        try:
            self.unpark_mouse()
            RL.overlay(active=False)
            RL.rpc("replay", {"op": "close_overlays"})
            RL.set_speed(4, uncapped=False)
            RL.rpc("menu")
        except Exception as e:  # noqa: BLE001
            self.log(f"leave: {e}")


    # ------------------------------------------------------------------ highlights
    def park_mouse(self):
        """Put the game's idea of the cursor where it triggers no tooltip and draws no pointer (the top-right corner of
        the window, outside the scaled game when the overlay is on). The real mouse is not touched."""
        try:
            i = RL.rpc("replay", {"op": "info"})
            RL.rpc("replay", {"op": "fake_mouse", "mouse": {"x": i["w"] - 2, "y": 2}})
        except Exception as e:  # noqa: BLE001
            self.log(f"park_mouse: {e}")

    def unpark_mouse(self):
        try:
            RL.rpc("replay", {"op": "fake_mouse", "mouse": {}})
        except Exception:  # noqa: BLE001
            pass

    def jump(self, target: int, caption: str, seconds: float = 1.4):
        seconds = seconds if abs(target - self.pos) >= 8 else 0.6
        """The visible jump along the timeline: the playhead glides to the target (gold ghost marker, SEEKING pill), then
        the game is really moved there (snapshot load)."""
        start = self.pos
        self.caption = caption
        self.mode = "seeking"
        steps = 18 if start != target else 0
        t0 = time.time()
        for i in range(1, steps + 1):
            e = i / steps
            e = 0.5 * e + 0.5 * (e * e * (3 - 2 * e))      # gentle ease: the glide is visible all the way
            p = int(round(start + (target - start) * e))
            self.push(pos=p, ghost=target, cur=self.cur_payload(p))
            time.sleep(max(0.0, t0 + seconds * i / steps - time.time()))
        self.seek(target, "highlight")
        self.push(ghost=-1)

    def run_highlights(self, sel: list[dict], speed_idx: int = RL.DEFAULT_SPEED_IDX, on_end=None):
        """Highlights cut: only the selected moments, at game speed x1.5, with a visible jump along the timeline between them."""
        self.start_game()
        self.pace.idx = speed_idx
        self.pace.apply(force=True)
        RL.overlay(active=True, view_only=True, visible=True, help=False, quiet=True, mode="paused",
                   speed=RL.speed_label(self.pace.level), pos=0, total=self.N, cur=self.cur_payload(0),
                   tl=RL.timeline_payload(self.r), ghost=-1)
        self.park_mouse()
        RL.poll()
        self.wait(0.8)
        t0 = time.time()
        for n, h in enumerate(sel):
            start = max(0, h["m"] - h["pre"])
            t1 = time.time()
            if start == self.pos and n > 0:
                self.caption = h["caption"]          # already there: just the new caption
                self.push()
            else:
                self.jump(start, h["caption"])
            self.pace.apply(force=True)
            self.mode = "playing"
            self.push()
            self.wait(0.4)
            while self.pos < h["m"]:
                self.play_next(announce=True)
            self.mode = "ended" if self.pos >= self.N else "playing"
            self.push()
            if self.pos >= self.N and on_end:
                on_end()
            self.wait(h["hold"])
            self.log(f"  moment {n + 1}/{len(sel)}: move {h['m']} ({time.time() - t1:.1f}s) {h['caption'][:80]}")
        self.caption = None
        self.log(f"highlights: {len(sel)} moments in {time.time() - t0:.0f}s, {self.resyncs} resyncs, {self.restores} restores")

    # ------------------------------------------------------------------ timed full recording for the interactive page
    def run_timed(self, rec, out_json: Path, gs: float = 4.0, gap: float = 0.25, end_hold: float = 5.0):
        """The whole run at one steady game speed with the overlay hidden (the game at full size), recorded; the wall-clock
        start and settle time of every move are written to out_json, with a white flash drawn by the mod at a known wall
        time, so replay_page.py can find it in the video and map wall time to video time."""
        import json as _json
        h = self.r["header"]
        # the game sits at the main menu: the overlay is on (hidden, quiet), the flash marks the clock
        if RL.rpc("gamestate").get("state") != "MENU":
            RL.rpc("menu")
            time.sleep(1.2)
        RL.overlay(active=True, view_only=True, visible=False, help=False, quiet=True, mode="playing", pos=0,
                   total=self.N, cur=self.cur_payload(0), tl=RL.timeline_payload(self.r), ghost=-1)
        self.park_mouse()
        if rec:
            rec.start()
        time.sleep(2.0)
        t_flash = time.time()
        RL.overlay(flash=0.6)
        t_flash_ret = time.time()
        time.sleep(1.8)
        self.start_game()
        RL.set_speed(gs, uncapped=False)
        self.pace.applied = None
        self.mode = "playing"
        self.wait(1.0)
        rows = []
        t_run = time.time()
        for k in range(1, self.N + 1):
            mv = self.moves[k - 1]
            t_start = time.time()
            f = self.exec_move(k, gs)
            self.pos = k
            t_settled = time.time()
            ok = self.matches(k, f)
            if not ok:
                f = RL.settle(min_wait=0.4, timeout=10.0)
                ok = self.matches(k, f)
            if not ok:
                self.resync(k)
                RL.set_speed(gs, uncapped=False)
            rows.append({"i": k, "start": t_start, "settled": t_settled, "ok": ok, "kind": mv["kind"]})
            if k % 25 == 0:
                self.log(f"  timed: move {k}/{self.N}, {time.time() - t_run:.0f}s")
            time.sleep(gap)
        t_end = time.time()
        time.sleep(end_hold)
        t_stop = time.time()
        Path(out_json).write_text(_json.dumps({
            "seed": h["seed"], "gamespeed": gs, "gap": gap, "flash_sent": t_flash, "flash_returned": t_flash_ret,
            "run_start": t_run, "end": t_end, "stop": t_stop, "moves": rows, "resyncs": self.resyncs,
            "restores": self.restores}, indent=1), encoding="utf-8")
        self.log(f"timed capture: {self.N} moves in {t_end - t_run:.0f}s, {sum(1 for r in rows if not r['ok'])} out of step")

    # ------------------------------------------------------------------ director's cut
    def run_director(self, hold: float = 1.2, fast_gs: float = 24.0, key_gs: float = 3.0, key_play_gs: float = 6.0,
                     end_hold: float = 7.0, on_end=None):
        """No input: routine moves at a very high game speed, key moments (the `major` ones) at a readable speed and a short
        hold on the moment's label."""
        self.start_game()
        tl = RL.timeline_payload(self.r)
        RL.overlay(active=True, view_only=True, visible=True, help=False, mode="playing", speed=RL.speed_label(fast_gs), pos=0,
                   total=self.N, cur=self.cur_payload(0), tl=tl)
        self.mode = "playing"
        RL.poll()
        major = set(self.major_pos)
        self.wait(1.0)
        t0 = time.time()
        applied = None
        for k in range(1, self.N + 1):
            mv = self.moves[k - 1]
            keyed = k in major or k == self.N
            gs = (key_play_gs if mv["kind"] == "play" else key_gs) if keyed else fast_gs
            if gs != applied:
                RL.set_speed(gs, uncapped=gs >= 8)
                applied = gs
            self.pos = k
            self.push(speed=RL.speed_label(gs))
            if keyed:
                self.wait(0.3)
            t1 = time.time()
            try:
                f = self.exec_move(k, gs, fast=True)
                self.pos = k
                ok = self.matches(k, f)
                if not ok:
                    f = RL.settle(min_wait=0.4, timeout=10.0)
                    ok = self.matches(k, f)
            except RL.GameError as e:
                self.log(f"move {k}: the game refused: {e}")
                ok = False
            self.ev("move", {"k": k, "ok": ok, "s": round(time.time() - t1, 2), "gs": gs})
            if not ok:
                self.resync(k)
                applied = None
            if k in major:
                self.push(toast=self.label_at.get(k), kind="info", ttl=hold + 0.8, speed=RL.speed_label(gs))
                self.wait(hold)
            if k % 25 == 0:
                self.log(f"  director: move {k}/{self.N}, {time.time() - t0:.0f}s")
        RL.set_speed(1.5)
        self.set_mode("ended", toast=self.label_at.get(self.N, "End of the run"), ttl=end_hold)
        if on_end:
            on_end()
        self.wait(end_hold)
        self.log(f"director's cut: {self.N} moves in {time.time() - t0:.0f}s, {self.resyncs} resyncs")
        agg: dict = {}
        for e in self.events:
            if e[1] == "move" and "gs" in e[2]:
                mv = self.moves[e[2]["k"] - 1]
                a = agg.setdefault(("key" if e[2]["k"] in major or e[2]["k"] == self.N else "routine", mv["kind"]), [0, 0.0])
                a[0] += 1
                a[1] += e[2]["s"]
        for (tier, kind), (n, sec) in sorted(agg.items(), key=lambda x: -x[1][1])[:12]:
            self.log(f"    {tier:8s} {kind:12s} {n:3d} moves {sec:6.1f}s ({sec / n:.2f}s each)")


# ---------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------


class Recorder:
    def __init__(self, out: str, fps: int = 30):
        self.out = out
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self.p = None
        self.fps = fps
        self._stop = False
        self._th = None
        self.refocused = 0

    def _keep_visible(self):
        import threading
        u = ctypes.windll.user32

        def loop():
            while not self._stop:
                h = _game_hwnd()
                if h and (u.IsIconic(h) or u.GetForegroundWindow() != h):
                    focus_game(topmost=True)
                    self.refocused += 1
                time.sleep(1.0)

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def start(self):
        focus_game(topmost=True)
        time.sleep(0.8)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-f", "gdigrab", "-framerate", str(self.fps),
               "-draw_mouse", "0", "-i", "title=Balatro", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", self.out]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(1.0)
        self._keep_visible()

    def stop(self):
        self._stop = True
        if not self.p:
            return
        try:
            self.p.stdin.write(b"q")
            self.p.stdin.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
        err = self.p.stderr.read().decode("utf-8", "replace") if self.p.stderr else ""
        if err.strip():
            print("ffmpeg:", err.strip()[-400:])
        release_topmost()
        if self.refocused:
            print(f"the game window had to be brought back to the front {self.refocused} time(s) while recording")
        self.p = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="replay directory (replay.json + snaps/) or replay.json")
    ap.add_argument("--director", action="store_true", help="play without input: fast through routine moves, hold at key moments")
    ap.add_argument("--record", metavar="OUT.mp4", help="capture the game window with ffmpeg")
    ap.add_argument("--paused", action="store_true", help="start paused at the first position")
    ap.add_argument("--start-at", type=int, default=0, help="jump to this move first")
    ap.add_argument("--speed", type=float, default=RL.SPEEDS[RL.DEFAULT_SPEED_IDX], help="start speed level (0.5 .. 16)")
    ap.add_argument("--no-launch", action="store_true", help="do not start the game")
    ap.add_argument("--exit-at-end", type=float, metavar="SECONDS", help="leave this long after the end of the run is reached")
    ap.add_argument("--hold", type=float, default=1.2, help="director: seconds to hold on a key moment")
    ap.add_argument("--fast-gs", type=float, default=24.0, help="director: game speed of routine moves")
    ap.add_argument("--key-gs", type=float, default=3.0, help="director: game speed of key moments")
    ap.add_argument("--key-play-gs", type=float, default=6.0, help="director: game speed of key moments that are hands")
    ap.add_argument("--end-hold", type=float, default=7.0, help="director / record: seconds to stay on the end screen")
    ap.add_argument("--highlights", action="store_true", help="a short cut: only the selected key moments at x1.5, with a visible jump along the timeline between them")
    ap.add_argument("--moments", help="highlights: comma-separated positions replacing the automatic selection, e.g. 12,57,140")
    ap.add_argument("--moment-hold", type=float, default=1.2, help="highlights: seconds held on each moment")
    ap.add_argument("--page-capture", metavar="DIR", help="record the whole run for the interactive page into DIR: full.mp4 and capture.json (needs no --record); overlay hidden, game at full size, steady game speed")
    ap.add_argument("--page-speed", type=float, default=4.0, help="page capture: the steady game speed")
    args = ap.parse_args()
    replay = RL.load_replay(args.replay)
    if not args.no_launch and not launch_game(4, True):
        return 2
    if not RL.server_up():
        print("the game is not serving")
        return 2
    idx = min(range(len(RL.SPEEDS)), key=lambda i: abs(RL.SPEEDS[i] - args.speed))
    v = Viewer(replay, director=args.director, speed_idx=idx)
    if args.page_capture:
        Path(args.page_capture).mkdir(parents=True, exist_ok=True)
        args.record = str(Path(args.page_capture) / "full.mp4")
    rec = Recorder(args.record) if args.record else None
    h = replay["header"]
    print(f"replay {h['seed']} {h['deck']} {h['stake']}: {v.N} moves, {len(replay['moments'])} key moments, "
          f"{len(v.snaps)} snapshots, result {h['result']['outcome']}", flush=True)
    try:
        if args.page_capture:
            v.run_timed(rec, Path(args.page_capture) / "capture.json", gs=args.page_speed, end_hold=args.end_hold)
        elif args.highlights:
            if rec:
                rec.start()
            sel = (RL.moments_from_list(replay, [int(x) for x in args.moments.split(",")], hold=args.moment_hold)
                   if args.moments else RL.select_highlights(replay, hold=args.moment_hold))
            for o in sel:
                print(f"  moment: move {o['m']:3d} (from {max(0, o['m'] - o['pre'])}, hold {o['hold']}s)  {o['caption']}")
            v.run_highlights(sel)
            v.wait(0.5)
        elif args.director:
            if rec:
                rec.start()
            v.park_mouse()
            v.run_director(hold=args.hold, end_hold=args.end_hold, fast_gs=args.fast_gs, key_gs=args.key_gs,
                           key_play_gs=args.key_play_gs)
        else:
            if rec:
                rec.start()
                print("recording: leave with Esc once the end screen has been shown")
            v.run(start_paused=args.paused, start_at=args.start_at, exit_at_end=args.exit_at_end)
    finally:
        if rec:
            rec.stop()
    if args.director or args.highlights or args.page_capture:
        v.leave()
    moves = [e[2] for e in v.events if e[1] == "move"]
    print(f"done: {len(moves)} moves played live, {sum(1 for m in moves if not m['ok'])} out of step, {v.resyncs} resyncs, "
          f"{len(v.seek_log)} seeks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
