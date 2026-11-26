"""recap_cut.py -- an OFFLINE recap video of a recorded run: the full timed capture, sped up, with information drawn on top.

    python harness/recap_cut.py [--full [--play-factor F]] [--edit EDIT.json] [--out recap.mp4]    (the edit list defaults to OUT.edit.json, written on the first run; edit it by hand and run again)

No game is started. Inputs (paths in the edit list, "inputs"): the full capture of replay_view.py --page-capture
(full.mp4 + capture.json: wall-clock start / settle time of every move), the replay.json of that run, and the per-move
state export of export_run.py (jokers, levels, money, moves in words). The move words of the export and the replay are
compared before anything is rendered. The video time of each move comes from the capture's flash (replay_page.find_flash).

Everything drawn (panel, notes, labels, cards) is drawn here with Pillow and system fonts (Arial); the only pictures from the
game are the frames of the capture itself.

THE EDIT LIST (JSON; every time range, speed, freeze, sentence and label is in it; move numbers are the replay's, `n_start` /
`n_settled` mean the video time at which move n starts / its animation has settled):
  title   {seconds, src (video time of the frame under the card), lines: [...]}
  ff      the fast-forward of the whole run: {from_move, to_move (the video runs up to the START of that move), seconds
          (output length without the freezes; the speed-up is derived and uniform), freezes: [{after_move, seconds, text}]}
  boss    {from_move, to_src, speed, note: {seconds, text}, labels: [{after_move | src, text, seconds}]}
  win     {src, seconds}
  end     {seconds, lines: [...]}
  panel   {width, joker_flash_seconds}
Output: the 1920x1080 file, a 1280x720 copy next to it, and the edit list used.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

SHOW = Path(os.environ.get("BALATRO_SHOWCASE_DIR", "showcase"))
FPS = 30
W, H = 1920, 1080
VX, VY, VW, VH = 20, 20, 1440, 810          # where the game footage sits (a 16:9 window, 0.75 scale)
PX, PY, PW, PH = 1480, 20, 420, 810         # the side panel
BAR_Y = 1012                                # progress bar

BG = (14, 20, 24)
PANEL_BG = (22, 31, 37)
WHITE = (245, 247, 248)
DIM = (150, 165, 172)
GOLD = (245, 196, 66)
GREEN = (96, 214, 150)
RED = (255, 120, 104)

DEFAULT_EDIT = {
    "inputs": {
        "capture_dir": str(SHOW / "page_capture_BLK00002"),
        "replay": str(SHOW / "replays/BLK00002/replay.json"),
        "export": str(SHOW / "runs/BLK00002.json"),
    },
    "title": {"seconds": 3.0, "src": 6.0, "lines": ["A neural net plays Balatro", "Gold stake, Black deck, seed BLK00002",
                                                   "It sees only what a player sees. No LLM."]},
    "ff": {"from_move": 1, "to_move": 282, "seconds": 26.0, "freezes": [
        {"after_move": 49, "seconds": 2.0, "text": "Ante 2: Riff-raff hands it Supernova and Green Joker. Both keep growing as it plays the same hand."},
        {"after_move": 106, "seconds": 2.0, "text": "It never stops trading: 15 jokers sold and 21 gained in this run."},
        {"after_move": 249, "seconds": 2.0, "text": "Ante 7: Pair is already level 19. It adds Space Joker: a 1 in 4 chance to level the played hand again."}]},
    "boss": {"from_move": 282, "to_src": 782.0, "speed": 1.3,
             "note": {"seconds": 3.0, "text": "Final boss: every card is debuffed until a joker is sold. It sells nothing. Pair is level 22: 375 chips before a single card counts."},
             "labels": [{"after_move": 283, "text": "138,375", "seconds": 2.6},
                        {"after_move": 284, "text": "140,625", "seconds": 2.6},
                        {"src": 779.0, "text": "Loyalty Card x4: 571,500", "seconds": 3.0}]},
    "win": {"src": 784.0, "seconds": 2.0},
    "end": {"seconds": 5.0, "lines": ["50 of its 60 hands were Pairs.", "It wins 23% at Gold on the Red deck, about 4% on this one.",
                                      "It always ends up here. Can you beat it?"]},
    "panel": {"joker_flash_seconds": 0.9},
    "time_overrides": {"285_settled": 779.5},
}

DEFAULT_FULL = {
    "inputs": DEFAULT_EDIT["inputs"],
    "title": {"seconds": 2.0, "src": 6.0, "lines": ["A neural net plays Balatro", "Gold stake, Black deck, seed BLK00002",
                                                   "It sees only what a player sees. No LLM."]},
    "full": {"play_factor": 1.0, "other_factor": 2.0, "boss_from_move": 282, "boss_factor": 1.0, "end_src": 786.0,
             "labels": [{"after_move": 283, "text": "138,375", "seconds": 2.6},
                        {"after_move": 284, "text": "140,625", "seconds": 2.6},
                        {"src": 779.0, "text": "Loyalty Card x4: 571,500", "seconds": 3.0}]},
    "end": DEFAULT_EDIT["end"],
    "panel": DEFAULT_EDIT["panel"],
    "time_overrides": DEFAULT_EDIT["time_overrides"],
}

FONT_R = "C:/Windows/Fonts/arial.ttf"
FONT_B = "C:/Windows/Fonts/arialbd.ttf"
_fonts: dict = {}


def font(size: int, bold: bool = True):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fonts[k]


def draw_suited(d, x, y, text, fnt, fill):
    """Text with the suit symbols in colour (red for hearts and diamonds); returns the end x."""
    for ch in text:
        col = RED if ch in "\u2665\u2666" else fill
        d.text((x, y), ch, font=fnt, fill=col)
        x += d.textlength(ch, font=fnt)
    return x


def wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_text(draw, text, width, max_lines=2, sizes=(60, 56, 52, 48, 44, 40, 36)):
    for s in sizes:
        f = font(s)
        lines = wrap(draw, text, f, width)
        if len(lines) <= max_lines:
            return f, lines, s
    raise SystemExit(f"text does not fit in {max_lines} lines: {text}")


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------


class Data:
    def __init__(self, ed: dict):
        import replay_page as P
        inp = ed["inputs"]
        cap_dir = Path(inp["capture_dir"])
        cap = json.loads((cap_dir / "capture.json").read_text(encoding="utf-8"))
        self.video = cap_dir / "full.mp4"
        self.rep = json.loads(Path(inp["replay"]).read_text(encoding="utf-8"))
        self.exp = json.loads(Path(inp["export"]).read_text(encoding="utf-8"))
        self.moves = self.rep["moves"]
        self.steps = self.exp["steps"]
        self.N = len(self.moves)
        # the export and the replay describe the same run: compare the move words of EVERY move
        bad = [k for k in range(1, self.N + 1) if self.steps[k - 1]["move"]["words"] != self.moves[k - 1]["words"]]
        if bad:
            raise SystemExit(f"export and replay disagree on the move words at {bad[:5]}")
        print(f"export and replay agree on the words of all {self.N} moves")
        off = P.find_flash(self.video) - (cap["flash_sent"] + 0.03)
        rows = {r["i"]: r for r in cap["moves"]}
        self.start = [None] + [rows[i]["start"] + off for i in range(1, self.N + 1)]
        self.settled = [None] + [rows[i]["settled"] + off for i in range(1, self.N + 1)]
        for key, val in (ed.get("time_overrides") or {}).items():       # e.g. "285_settled": the win screen never reports idle
            n, which = key.split("_")
            (self.start if which == "start" else self.settled)[int(n)] = float(val)
        self.stop = cap["stop"] + off
        self.game_speed = cap.get("gamespeed", 4.0)
        # cumulative counters after k moves
        self.hands = [0] * (self.N + 1)
        self.pairs = [0] * (self.N + 1)
        self.rerolls = [0] * (self.N + 1)
        self.gained = [0] * (self.N + 1)
        self.sold = [0] * (self.N + 1)
        for k in range(1, self.N + 1):
            m = self.moves[k - 1]
            self.hands[k] = self.hands[k - 1] + (1 if m["kind"] == "play" else 0)
            self.pairs[k] = self.pairs[k - 1] + (1 if m["kind"] == "play" and (m.get("play") or {}).get("hand") == "Pair" else 0)
            self.rerolls[k] = self.rerolls[k - 1] + (1 if m["kind"] == "reroll" else 0)
            prev = [j["name"] for j in self.steps[k - 1]["jokers"]]
            cur = [j["name"] for j in self.steps[k]["jokers"]]
            from collections import Counter
            a, b = Counter(prev), Counter(cur)
            self.gained[k] = self.gained[k - 1] + sum((b - a).values())
            self.sold[k] = self.sold[k - 1] + sum((a - b).values())
        self.bands = self.rep["ante_bands"]
        # cross-check the panel counters against the EXPORT alone (move types and play results of its steps)
        h = p = r = 0
        for k in range(1, self.N + 1):
            mv = self.steps[k - 1]["move"]
            if mv["type"] == "play":
                h += 1
                p += 1 if ((self.steps[k - 1].get("result") or {}).get("play") or {}).get("hand") == "Pair" else 0
            r += 1 if mv["type"] == "reroll" else 0
            assert (h, p, r) == (self.hands[k], self.pairs[k], self.rerolls[k]), (k, (h, p, r), (self.hands[k], self.pairs[k], self.rerolls[k]))
        print(f"panel counters agree with the export for every move (final: {h} hands, {p} Pairs, {r} rerolls, "
              f"{self.gained[-1]} jokers gained, {self.sold[-1]} sold, Pair level {self.steps[-1]['levels']['Pair'][0]})")

    def t(self, spec) -> float:
        """'282_start' / '282_settled' / a number -> video time."""
        if isinstance(spec, (int, float)):
            return float(spec)
        n, which = spec.split("_")
        return (self.start if which == "start" else self.settled)[int(n)]

    def done_at(self, t: float) -> int:
        """Number of moves whose animation has settled at video time t."""
        return bisect.bisect_right(self.settled[1:], t)

    def progress_at(self, t: float) -> float:
        k = self.done_at(t)
        if k >= self.N:
            return 1.0
        s, e = self.start[k + 1], self.settled[k + 1]
        f = min(1.0, max(0.0, (t - s) / max(1e-6, e - s)))
        return (k + f) / self.N


# ---------------------------------------------------------------------------------------------------------------------
# panel and bar
# ---------------------------------------------------------------------------------------------------------------------


def blind_line(step: dict) -> str:
    scr = step["screen"]
    b = step.get("blind")
    if scr == "play" and b:
        return f"{b['name']}   {int(b.get('score', 0)):,} / {int(b['req']):,}"
    return {"shop": "In the shop", "pack": "Opening a pack", "blind_select": "Choosing a blind", "cash_out": "Round won: cash out",
            "over": "Run complete"}.get(scr, scr)


def draw_panel(D: Data, k: int, flash: dict) -> Image.Image:
    """The side panel for the position after k moves; `flash` = joker names to highlight."""
    st = D.steps[k]
    im = Image.new("RGB", (PW, PH), PANEL_BG)
    d = ImageDraw.Draw(im)
    y = 14
    d.text((20, y), f"ANTE {min(st['ante'], 8)} / 8", font=font(60), fill=GOLD)
    y += 74
    d.text((20, y), blind_line(st), font=font(25, False), fill=WHITE)
    y += 44
    d.text((20, y), f"${st['money']}", font=font(60), fill=GREEN)
    y += 84
    d.line((20, y, PW - 20, y), fill=(60, 78, 88), width=2)
    y += 12
    d.text((20, y), "Hands played", font=font(24, False), fill=DIM)
    d.text((20, y + 26), f"{D.hands[k]}", font=font(50), fill=WHITE)
    d.text((20 + d.textlength(f"{D.hands[k]}", font=font(50)) + 18, y + 40), f"(Pairs: {D.pairs[k]})", font=font(32), fill=WHITE)
    y += 92
    d.text((20, y), "Pair level", font=font(24, False), fill=DIM)
    d.text((20, y + 26), f"{st['levels']['Pair'][0]}", font=font(64), fill=GOLD)
    y += 106
    d.text((20, y), "Jokers", font=font(24, False), fill=DIM)
    d.text((20, y + 26), f"{D.gained[k]} gained, {D.sold[k]} sold", font=font(32), fill=WHITE)
    y += 72
    d.text((20, y), "Rerolls", font=font(24, False), fill=DIM)
    d.text((140, y - 4), f"{D.rerolls[k]}", font=font(36), fill=WHITE)
    y += 44
    d.line((20, y, PW - 20, y), fill=(60, 78, 88), width=2)
    y += 8
    for j in st["jokers"][:6]:
        name = j["name"]
        if name in flash:
            d.rounded_rectangle((12, y, PW - 12, y + 40), radius=8, fill=GOLD)
            d.text((22, y + 3), name, font=font(31), fill=(20, 24, 28))
        else:
            d.text((22, y + 3), name, font=font(31, False), fill=WHITE)
        y += 44
    return im


def draw_bar(d: ImageDraw.ImageDraw, D: Data, frac: float):
    x0, x1 = 30, W - 30
    d.rounded_rectangle((x0, BAR_Y, x1, BAR_Y + 18), radius=9, fill=(40, 54, 62))
    xe = x0 + (x1 - x0) * frac
    if xe > x0 + 4:
        d.rounded_rectangle((x0, BAR_Y, xe, BAR_Y + 18), radius=9, fill=GOLD)
    for b in D.bands:
        xa = x0 + (x1 - x0) * b["s"] / D.N
        d.line((xa, BAR_Y - 6, xa, BAR_Y + 24), fill=WHITE if b["s"] else (40, 54, 62), width=3)
        xm = x0 + (x1 - x0) * (b["s"] + b["e"]) / 2 / D.N
        t = f"ANTE {b['a']}"
        d.text((xm - d.textlength(t, font=font(22, False)) / 2, BAR_Y - 32), t, font=font(22, False), fill=DIM)


# ---------------------------------------------------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------------------------------------------------


def decode(video: Path, t0: float, dur_src: float, speed: float, w: int, h: int):
    """Yield RGB frames (bytes) of video[t0, t0+dur_src] sped up `speed` times at FPS."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur_src:.3f}", "-i", str(video), "-vf",
           f"setpts=(PTS-STARTPTS)/{speed:.5f},fps={FPS},scale={w}:{h}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield buf
    p.wait()


def one_frame(video: Path, t: float, w: int, h: int) -> Image.Image:
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale={w}:{h}:flags=bilinear",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return Image.frombytes("RGB", (w, h), out)



# ---------------------------------------------------------------------------------------------------------------------
# the replay viewer's look (top strip + bottom timeline), redrawn from the Lua overlay code (mod_patches/replay_view.lua)
# ---------------------------------------------------------------------------------------------------------------------

R_TOP, R_BOT = 50, 120                       # strip heights at 1080p (layout(): top_h; pad + label + band + mark + 4)
R_S = (H - R_BOT - R_TOP) / H                # the game is drawn at this scale between the strips
R_VW, R_VH = round(W * R_S), round(H * R_S)
R_VX, R_VY = (W - R_VW) // 2, R_TOP
BG0 = (11, 15, 17)
C_BLUE, C_ORANGE, C_PURPLE = (0, 158, 255), (255, 153, 0), (168, 115, 242)
C_GOLD, C_RED, C_GREEN, C_DIM = (235, 191, 89), (255, 94, 84), (74, 194, 145), (158, 173, 179)
C_TEXT = (245, 245, 240)
FSC = 1.0                                     # the game's pixel font is smaller per point than Arial: scale the sizes


def blend(c, a, base):
    return tuple(int(round(c[i] * a + base[i] * (1 - a))) for i in range(3))


STRIP = blend((14, 19, 22), 0.86, BG0)
MARKBG = blend((26, 33, 37), 0.92, STRIP)
KIND = {"boss": (1, C_RED), "big_hand": (1, C_GOLD), "close_call": (1, C_RED), "value_up": (1, C_GREEN), "value_down": (1, C_ORANGE),
        "win": (1, C_GOLD), "loss": (1, C_RED), "joker_buy": (2, C_BLUE), "joker_sell": (2, C_ORANGE), "voucher": (2, C_PURPLE),
        "skip": (2, C_DIM), "blind_start": (0, C_DIM), "blind_clear": (0, C_GREEN)}
KIND_LABEL = {"boss": "Boss blind", "big_hand": "Big hand", "close_call": "Close call", "value_up": "Value jump", "value_down": "Value drop",
              "win": "Win", "loss": "Loss", "joker_buy": "Joker bought", "joker_sell": "Joker sold", "voucher": "Voucher", "skip": "Skip",
              "blind_start": "Blind start", "blind_clear": "Blind cleared"}


_rf: dict = {}


def rfont(px: int, bold: bool = True):
    """Arial Narrow (Bold): the closest system font to the game's narrow pixel font."""
    k = (px, bold)
    if k not in _rf:
        _rf[k] = ImageFont.truetype("C:/Windows/Fonts/ARIALNB.TTF" if bold else "C:/Windows/Fonts/ARIALN.TTF", max(9, int(round(px * FSC))))
    return _rf[k]


def suit_shape(d, k, cx, cy, r, col):
    if k == "H":
        rr = r * 0.52
        d.ellipse((cx - rr - rr, cy - r * 0.25 - rr, cx - rr + rr, cy - r * 0.25 + rr), fill=col)
        d.ellipse((cx + rr - rr, cy - r * 0.25 - rr, cx + rr + rr, cy - r * 0.25 + rr), fill=col)
        d.polygon([(cx - r * 1.02, cy - r * 0.05), (cx + r * 1.02, cy - r * 0.05), (cx, cy + r)], fill=col)
    elif k == "D":
        d.polygon([(cx, cy - r), (cx + r * 0.75, cy), (cx, cy + r), (cx - r * 0.75, cy)], fill=col)
    elif k == "S":
        rr = r * 0.52
        d.ellipse((cx - rr - rr, cy + r * 0.22 - rr, cx - rr + rr, cy + r * 0.22 + rr), fill=col)
        d.ellipse((cx + rr - rr, cy + r * 0.22 - rr, cx + rr + rr, cy + r * 0.22 + rr), fill=col)
        d.polygon([(cx - r * 1.02, cy + r * 0.02), (cx + r * 1.02, cy + r * 0.02), (cx, cy - r)], fill=col)
        d.polygon([(cx, cy + r * 0.1), (cx - r * 0.4, cy + r), (cx + r * 0.4, cy + r)], fill=col)
    else:
        rr = r * 0.46
        for ox, oy in ((0, -0.45), (-0.55, 0.2), (0.55, 0.2)):
            d.ellipse((cx + ox * r - rr, cy + oy * r - rr, cx + ox * r + rr, cy + oy * r + rr), fill=col)
        d.polygon([(cx, cy), (cx - r * 0.4, cy + r), (cx + r * 0.4, cy + r)], fill=col)


SUITS = {"\u2660": "S", "\u2665": "H", "\u2666": "D", "\u2663": "C"}


def draw_runs(d, x, cy, text, fnt, col):
    """Text whose suit symbols are drawn as shapes (as the live overlay does); returns the width."""
    x0 = x
    for ch in text:
        k = SUITS.get(ch)
        if k:
            w = fnt.size * 0.74
            suit_shape(d, k, x + w / 2, cy + fnt.size * 0.02, fnt.size * 0.36, C_RED if k in "HD" else (219, 230, 235))
            x += w
        else:
            d.text((x, cy), ch, font=fnt, fill=col, anchor="lm")
            x += d.textlength(ch, font=fnt)
    return x - x0


def runs_width(d, text, fnt):
    return sum(fnt.size * 0.74 if ch in SUITS else d.textlength(ch, font=fnt) for ch in text)


def fit_runs(d, text, fnt, maxw):
    if runs_width(d, text, fnt) <= maxw:
        return text
    out = ""
    for ch in text:
        if runs_width(d, out + ch + "...", fnt) > maxw:
            break
        out += ch
    return out + "..."


def marker_shape(d, kind, cx, cy, s):
    if kind == "joker_buy":
        d.polygon([(cx, cy - s), (cx + s, cy + s * 0.8), (cx - s, cy + s * 0.8)], fill=C_BLUE)
    elif kind == "joker_sell":
        d.polygon([(cx, cy + s), (cx + s, cy - s * 0.8), (cx - s, cy - s * 0.8)], fill=C_ORANGE)
    elif kind == "voucher":
        d.rectangle((cx - s * 0.8, cy - s * 0.8, cx + s * 0.8, cy + s * 0.8), fill=C_PURPLE)
    elif kind == "skip":
        d.rectangle((cx - s * 0.7, cy - s * 0.25, cx + s * 0.7, cy + s * 0.25), fill=C_DIM)
    elif kind == "boss":
        d.polygon([(cx, cy - s * 1.15), (cx + s * 0.95, cy), (cx, cy + s * 1.15), (cx - s * 0.95, cy)], fill=C_RED)
        d.polygon([(cx, cy - s * 0.5), (cx + s * 0.4, cy), (cx, cy + s * 0.5), (cx - s * 0.4, cy)], fill=(26, 5, 5))
    elif kind == "big_hand":
        t = s * 1.25
        d.polygon([(cx, cy - t), (cx + t * 0.32, cy - t * 0.32), (cx + t, cy), (cx + t * 0.32, cy + t * 0.32), (cx, cy + t),
                   (cx - t * 0.32, cy + t * 0.32), (cx - t, cy), (cx - t * 0.32, cy - t * 0.32)], fill=C_GOLD)
    elif kind == "close_call":
        d.ellipse((cx - s, cy - s, cx + s, cy + s), fill=C_RED)
        d.rectangle((cx - s * 0.12, cy - s * 0.6, cx + s * 0.12, cy + s * 0.1), fill=(255, 255, 255))
        d.rectangle((cx - s * 0.12, cy + s * 0.32, cx + s * 0.12, cy + s * 0.58), fill=(255, 255, 255))
    elif kind == "value_up":
        d.polygon([(cx, cy - s), (cx + s, cy + s * 0.1), (cx + s * 0.4, cy + s * 0.1), (cx + s * 0.4, cy + s), (cx - s * 0.4, cy + s),
                   (cx - s * 0.4, cy + s * 0.1), (cx - s, cy + s * 0.1)], fill=C_GREEN)
    elif kind == "value_down":
        d.polygon([(cx, cy + s), (cx + s, cy - s * 0.1), (cx + s * 0.4, cy - s * 0.1), (cx + s * 0.4, cy - s), (cx - s * 0.4, cy - s),
                   (cx - s * 0.4, cy - s * 0.1), (cx - s, cy - s * 0.1)], fill=C_ORANGE)
    elif kind == "win":
        d.ellipse((cx - s * 1.3, cy - s * 1.3, cx + s * 1.3, cy + s * 1.3), fill=C_GOLD)
        d.polygon([(cx, cy - s * 0.8), (cx + s * 0.25, cy - s * 0.2), (cx + s * 0.85, cy - s * 0.2), (cx + s * 0.38, cy + s * 0.18),
                   (cx + s * 0.55, cy + s * 0.8), (cx, cy + s * 0.42), (cx - s * 0.55, cy + s * 0.8), (cx - s * 0.38, cy + s * 0.18),
                   (cx - s * 0.85, cy - s * 0.2), (cx - s * 0.25, cy - s * 0.2)], fill=(89, 56, 5))
    elif kind == "loss":
        d.ellipse((cx - s * 1.3, cy - s * 1.3, cx + s * 1.3, cy + s * 1.3), fill=C_RED)
        d.line((cx - s * 0.55, cy - s * 0.55, cx + s * 0.55, cy + s * 0.55), fill=(26, 5, 5), width=3)
        d.line((cx + s * 0.55, cy - s * 0.55, cx - s * 0.55, cy + s * 0.55), fill=(26, 5, 5), width=3)


class ReplayUI:
    """The replay viewer's overlay, offline: top strip (state pill, MOVE n / N, the move in words, AI value estimate with its bar),
    bottom timeline (label of the nearest key moment, ante bands, markers, value curve, playhead). Same layout code as
    BB_REPLAY.layout / draw_top / draw_bottom at 1080p."""

    X0, X1 = 30, W - 30
    BOT_Y = H - R_BOT
    BAND_Y = BOT_Y + 6 + 26
    MARK_Y = BAND_Y + 18
    MARK_H = 66
    TL_Y0, TL_Y1 = BAND_Y, MARK_Y + MARK_H

    def __init__(self, D: Data):
        self.D = D
        self.total = D.N
        self.vals = [m.get("value") or 0.0 for m in D.moves]
        self.marks = D.rep["moments"]
        self.top_cache: dict = {}
        self.label_cache: dict = {}
        self.base = self.build_base()

    def mx(self, m: float) -> float:
        return self.X0 + (self.X1 - self.X0) * m / self.total

    def build_base(self) -> Image.Image:
        im = Image.new("RGB", (W, H), BG0)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, R_TOP), fill=STRIP)
        d.rectangle((0, R_TOP - 2, W, R_TOP), fill=blend(C_GOLD, 0.8, STRIP))
        d.rectangle((0, self.BOT_Y, W, H), fill=STRIP)
        d.rectangle((0, self.BOT_Y, W, self.BOT_Y + 2), fill=blend(C_GOLD, 0.8, STRIP))
        # ante bands
        for i, a in enumerate(self.D.bands):
            xa, xb = self.mx(a["s"]), self.mx(a["e"])
            d.rectangle((xa, self.BAND_Y, max(xa + 1, xb), self.BAND_Y + 18), fill=(41, 56, 64) if i % 2 == 0 else (31, 43, 51))
            if xb - xa > 46:
                d.text((xa + 4, self.BAND_Y + 9), f"ANTE {a['a']}", font=rfont(16, False), fill=C_DIM, anchor="lm")
        d.rectangle((self.X0, self.MARK_Y, self.X1, self.MARK_Y + self.MARK_H), fill=MARKBG)
        # value curve and the level-1 line
        vmax = max(1.2, max(self.vals))
        pts = [(self.mx(i), self.MARK_Y + self.MARK_H - 3 - min(1, max(0, v / vmax)) * (self.MARK_H - 8)) for i, v in enumerate(self.vals)]
        y1 = self.MARK_Y + self.MARK_H - 3 - min(1, 1 / vmax) * (self.MARK_H - 8)
        d.rectangle((self.X0, y1, self.X1, y1), fill=blend((255, 255, 255), 0.18, MARKBG))
        d.line(pts, fill=blend(C_BLUE, 0.6, MARKBG), width=2)
        # blind ticks on the band row, then the icons
        for m in self.marks:
            if m["k"] in ("blind_start", "blind_clear"):
                x = self.mx(m["m"])
                d.rectangle((x - 1.5, self.BAND_Y + 18 - 9, x + 1.5, self.BAND_Y + 18), fill=blend(KIND[m["k"]][1], 0.95 if m["k"] == "blind_clear" else 0.6, (36, 49, 57)))
        ys = {1: self.MARK_Y + 19, 2: self.MARK_Y + self.MARK_H - 19}
        for m in self.marks:
            lane = KIND.get(m["k"], (0,))[0]
            if lane > 0:
                marker_shape(d, m["k"], self.mx(m["m"]), ys[lane], 8.5)
        return im

    def nearest(self, pos: int):
        best, bd = None, None
        for mk in self.marks:
            dd = abs(mk["m"] - pos)
            if bd is None or dd < bd or (dd == bd and mk["m"] <= pos):
                best, bd = mk, dd
        return best, bd

    def top_strip(self, k: int, speed: str, words: str) -> Image.Image:
        key = (k, speed, words)
        if key in self.top_cache:
            return self.top_cache[key]
        im = self.base.crop((0, 0, W, R_TOP)).copy()
        d = ImageDraw.Draw(im)
        # state pill: PLAYING + the real effective speed
        fb = rfont(22)
        text = f"PLAYING  {speed}"
        tw = d.textlength(text, font=fb)
        h = R_TOP - 16
        iw = h * 0.9
        w = iw + tw + 22
        d.rounded_rectangle((12, 8, 12 + w, 8 + h), radius=6, fill=blend(C_GREEN, 0.2, STRIP), outline=C_GREEN, width=2)
        cx, cy, sz = 12 + 10 + iw * 0.4, 8 + h / 2, h * 0.27
        d.polygon([(cx - sz * 0.7, cy - sz), (cx - sz * 0.7, cy + sz), (cx + sz, cy)], fill=C_GREEN)
        d.text((12 + 10 + iw, cy), text, font=fb, fill=C_GREEN, anchor="lm")
        x = 12 + w + 16
        # value block (right)
        v = self.vals[k - 1]
        vcol = C_GREEN if v >= 0.75 else (C_GOLD if v >= 0.35 else C_RED)
        fl, fs = rfont(30), rfont(16)
        vtxt = f"{v:.2f}"
        bw = max(d.textlength(vtxt, font=fl), d.textlength("AI value estimate", font=fs))
        bx = W - 12 - bw - 70
        bxx = W - 12 - 56
        d.rectangle((bxx, 12, bxx + 56, 12 + 26), fill=blend((255, 255, 255), 0.12, STRIP))
        f = max(0.0, min(1.0, v / 1.5))
        d.rectangle((bxx, 12 + 26 * (1 - f), bxx + 56, 12 + 26), fill=vcol)
        ty = 12 + 26 * (1 - 1 / 1.5)
        d.rectangle((bxx - 3, ty, bxx + 59, ty + 1), fill=blend((255, 255, 255), 0.7, STRIP))
        d.text((bx, 6), "AI value estimate", font=fs, fill=C_DIM, anchor="lt")
        d.text((bx, 46), vtxt, font=fl, fill=vcol, anchor="ls")
        # MOVE n / N and the words
        fb2 = rfont(24)
        mtxt = f"MOVE {k} / {self.total}"
        d.text((x, 25), mtxt, font=fb2, fill=C_GOLD, anchor="lm")
        x += d.textlength(mtxt, font=fb2) + 18
        fm = rfont(22)
        draw_runs(d, x, 25, fit_runs(d, words, fm, bx - x - 18), fm, C_TEXT)
        self.top_cache[key] = im
        return im

    def label_row(self, k: int) -> Image.Image:
        if k in self.label_cache:
            return self.label_cache[k]
        y0 = self.BOT_Y + 6
        im = self.base.crop((0, y0, W, y0 + 26)).copy()
        d = ImageDraw.Draw(im)
        fm, fs = rfont(22), rfont(16)
        cy = 13
        mk, dd = self.nearest(k)
        if mk:
            lx = self.X0
            if mk["k"] in KIND and KIND[mk["k"]][0] > 0:
                marker_shape(d, mk["k"], lx + 10, cy, 8)
            lx += 30
            rel = "here" if dd == 0 else (f"{dd} move{'s' if dd != 1 else ''} earlier" if mk["m"] < k else f"{dd} move{'s' if dd != 1 else ''} ahead")
            lbl = fit_runs(d, mk["l"], fm, W * 0.62)
            w = runs_width(d, lbl, fm)
            draw_runs(d, lx, cy, lbl, fm, C_TEXT)
            d.text((lx + w + 12, cy + 4), f"move {mk['m']} - {rel}", font=fs, fill=C_DIM, anchor="lm")
        d.text((self.X1, cy), f"move {k} / {self.total}", font=fm, fill=C_TEXT, anchor="rm")
        self.label_cache[k] = im
        return im

    def frame(self, video_img: Image.Image, t: float, speed: str) -> Image.Image:
        D = self.D
        k = max(1, bisect.bisect_right(D.start[1:], t))          # the move being shown (the one in progress)
        mv = D.moves[k - 1]
        words = mv["words"] + (f"   =   {mv['result']}" if mv.get("result") and t >= D.settled[k] else "")
        im = self.base.copy()
        im.paste(video_img, (R_VX, R_VY))
        im.paste(self.top_strip(k, speed, words), (0, 0))
        im.paste(self.label_row(k), (0, self.BOT_Y + 6))
        d = ImageDraw.Draw(im)
        px = self.mx(k)
        d.rectangle((px - 1, self.TL_Y0 - 2, px + 1.5, self.TL_Y1 + 2), fill=(255, 255, 255))
        d.polygon([(px - 6, self.TL_Y0 - 6), (px + 6, self.TL_Y0 - 6), (px, self.TL_Y0 + 2)], fill=(255, 255, 255))
        return im



class Renderer:
    def __init__(self, D: Data, ed: dict, out: Path):
        self.D, self.ed = D, ed
        self.enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                     "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                    stdin=subprocess.PIPE)
        self.out_t = 0.0
        self.n_frames = 0
        self.ui = ed.get("ui", "sidepanel")
        self.rui = ReplayUI(D) if self.ui == "replay" else None
        self.first_seen: dict = {}      # joker name -> output time it first appeared
        self.panel_cache: tuple = (None, None)
        self.sections: list = []

    def put(self, im: Image.Image):
        self.enc.stdin.write(im.tobytes())
        self.n_frames += 1
        self.out_t = self.n_frames / FPS

    def panel(self, k: int) -> Image.Image:
        flash_s = self.ed["panel"]["joker_flash_seconds"]
        st = self.D.steps[k]
        now = {j["name"] for j in st["jokers"]}
        for n in list(self.first_seen):
            if n not in now:
                del self.first_seen[n]        # sold: if it comes back it is new again
        for j in st["jokers"]:
            self.first_seen.setdefault(j["name"], self.out_t if self.n_frames else -99)
        flash = frozenset(n for n, t in self.first_seen.items() if self.out_t - t < flash_s and t > -50)
        key = (k, flash)
        if self.panel_cache[0] != key:
            self.panel_cache = (key, draw_panel(self.D, k, dict.fromkeys(flash)))
        return self.panel_cache[1]

    def move_text(self, t: float) -> str:
        """What the AI is doing at video time t: the move in progress (words), with the result of a hand once it has landed."""
        D = self.D
        k = max(1, bisect.bisect_right(D.start[1:], t))
        mv = D.moves[k - 1]
        txt = f"Move {k}:  {mv['words']}"
        if mv.get("result") and t >= D.settled[k]:
            txt += f"   =   {mv['result']}"
        return txt

    def compose(self, video_img: Image.Image | None, src_t: float, label: str | None = None, panel_k: int | None = None, dim: float = 1.0,
                frac: float | None = None, move_line: bool = False) -> Image.Image:
        canvas = Image.new("RGB", (W, H), BG)
        if video_img is not None:
            v = video_img if dim == 1.0 else ImageEnhance.Brightness(video_img).enhance(dim)
            canvas.paste(v, (VX, VY))
        k = self.D.done_at(src_t) if panel_k is None else panel_k
        canvas.paste(self.panel(k), (PX, PY))
        d = ImageDraw.Draw(canvas)
        draw_bar(d, self.D, self.D.progress_at(src_t) if frac is None else frac)
        shown = max(1, bisect.bisect_right(self.D.start[1:], src_t)) if move_line else k
        d.text((30, BAR_Y + 24), f"move {shown} / {self.D.N}", font=font(22, False), fill=DIM)
        if move_line:
            f = font(50)
            txt = self.move_text(src_t)
            while d.textlength(txt, font=f) > W - 60 and f.size > 34:
                f = font(f.size - 2)
            draw_suited(d, 30, 852, txt, f, WHITE)
        if label and move_line:
            f = font(54)
            tw = d.textlength(label, font=f)
            cx = VX + VW / 2
            d.rounded_rectangle((cx - tw / 2 - 26, 914, cx + tw / 2 + 26, 976), radius=16, fill=(30, 42, 50), outline=GOLD, width=4)
            d.text((cx - tw / 2, 914 + 1), label, font=f, fill=GOLD)
        elif label:
            f = font(84)
            tw = d.textlength(label, font=f)
            cx = VX + VW / 2
            d.rounded_rectangle((cx - tw / 2 - 36, 852, cx + tw / 2 + 36, 852 + 128), radius=22, fill=(30, 42, 50), outline=GOLD, width=4)
            d.text((cx - tw / 2, 852 + 14), label, font=f, fill=GOLD)
        return canvas

    def note_box(self, canvas: Image.Image, text: str, max_lines: int = 2):
        d = ImageDraw.Draw(canvas)
        bw = VW - 160
        f, lines, size = fit_text(d, text, bw - 80, max_lines)
        lh = int(size * 1.25)
        bh = lh * len(lines) + 70
        x0, y0 = VX + (VW - bw) / 2, VY + (VH - bh) / 2
        d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), radius=26, fill=(12, 18, 22), outline=GOLD, width=5)
        for i, ln in enumerate(lines):
            d.text((x0 + 40, y0 + 35 + i * lh), ln, font=f, fill=WHITE)
        return lines

    def card(self, base: Image.Image, lines: list[str], sizes: list[int], dim: float):
        im = ImageEnhance.Brightness(base).enhance(dim)
        d = ImageDraw.Draw(im)
        total = sum(int(s * 1.5) for s in sizes)
        y = (H - total) / 2
        for ln, s in zip(lines, sizes):
            f = font(s)
            while d.textlength(ln, font=f) > W - 160 and s > 30:
                s -= 2
                f = font(s)
            d.text(((W - d.textlength(ln, font=f)) / 2, y), ln, font=f, fill=WHITE if s < 70 else GOLD)
            y += int(s * 1.5)
        return im

    # ---- sections ------------------------------------------------------------------------------------------------
    def run(self):
        ed, D = self.ed, self.D
        t_start = time.time()
        # 1. title card
        t = ed["title"]
        base = one_frame(D.video, t["src"], W, H)
        im = self.card(base, t["lines"], [78, 52, 44], 0.28)
        for _ in range(int(t["seconds"] * FPS)):
            self.put(im)
        self.mark("title", t["seconds"])
        # 2. the whole run in fast-forward with freezes
        ff = ed["ff"]
        a, b = D.t(f"{ff['from_move']}_start"), D.t(f"{ff['to_move']}_start")
        freezes = sorted(ff["freezes"], key=lambda f: f["after_move"])
        speed = (b - a) / ff["seconds"]
        print(f"fast-forward: {b - a:.0f} s of footage in {ff['seconds']} s = x{speed:.1f}")
        cuts = [a] + [D.t(f"{f['after_move']}_settled") for f in freezes] + [b]
        t0_out = self.out_t
        for i in range(len(cuts) - 1):
            self.span(cuts[i], cuts[i + 1], speed)
            if i < len(freezes):
                fz = freezes[i]
                st = cuts[i + 1]
                k = D.done_at(st + 0.01)
                vid = one_frame(D.video, st, VW, VH)
                canvas = self.compose(vid, st + 0.01, dim=0.5, panel_k=k)
                self.note_box(canvas, fz["text"])
                for _ in range(int(fz["seconds"] * FPS)):
                    self.put(canvas)
        self.mark("fast-forward + freezes", self.out_t - t0_out)
        # 4. the final boss
        bs = ed["boss"]
        a = D.t(f"{bs['from_move']}_start")
        b = bs["to_src"]
        vid = one_frame(D.video, a, VW, VH)
        canvas = self.compose(vid, a, dim=0.5)
        self.note_box(canvas, bs["note"]["text"])
        for _ in range(int(bs["note"]["seconds"] * FPS)):
            self.put(canvas)
        labels = []
        for lb in bs["labels"]:
            src = D.t(f"{lb['after_move']}_settled") if "after_move" in lb else lb["src"]
            labels.append((src, lb["text"], lb["seconds"]))
        t_out0 = self.out_t
        self.span(a, b, bs["speed"], labels=labels, out0=t_out0)
        self.mark("final boss", self.out_t - t_out0 + bs["note"]["seconds"])
        # 5. the win screen, then the end card
        w = ed["win"]
        t_w = self.out_t
        self.span(w["src"], w["src"] + w["seconds"], 1.0)
        base = one_frame(D.video, w["src"] + w["seconds"], W, H)
        self.mark("win screen", self.out_t - t_w)
        e = ed["end"]
        im = self.card(base, e["lines"], [64, 50, 56], 0.10)
        for _ in range(int(e["seconds"] * FPS)):
            self.put(im)
        self.mark("end card", e["seconds"])
        self.enc.stdin.close()
        self.enc.wait()
        print(f"rendered {self.n_frames} frames = {self.n_frames / FPS:.1f} s in {time.time() - t_start:.0f} s")

    def run_full(self, play_factor: float | None = None):
        """The whole run, move 1 to the win screen: plays at one speed, everything else at another, the final boss at its own,
        changed only at move boundaries; side panel, progress bar and the current move in words; no freezes."""
        ed, D = self.ed, self.D
        fl = ed["full"]
        pf = fl["play_factor"] if play_factor is None else play_factor
        t_start = time.time()
        t = ed["title"]
        base = one_frame(D.video, t["src"], W, H)
        im = self.card(base, t["lines"], [78, 52, 44], 0.28)
        for _ in range(int(t["seconds"] * FPS)):
            self.put(im)
        self.mark("title", t["seconds"])
        # speed per move, merged into runs of equal speed (a run starts where a move starts)
        runs: list[list] = []
        for k in range(1, D.N + 1):
            a = D.start[k]
            b = D.start[k + 1] if k < D.N else fl["end_src"]
            if k >= fl["boss_from_move"]:
                f = fl["boss_factor"]
            else:
                f = pf if D.steps[k - 1]["screen"] == "play" else fl["other_factor"]
            if runs and runs[-1][2] == f and abs(runs[-1][1] - a) < 1e-6:
                runs[-1][1] = b
            else:
                runs.append([a, b, f, k])
        src_play = sum(r[1] - r[0] for r in runs if r[2] == pf)
        src_other = sum(r[1] - r[0] for r in runs if r[2] == fl["other_factor"])
        print(f"full run: {len(runs)} runs; footage at x{pf}: {src_play:.0f} s, at x{fl['other_factor']}: {src_other:.0f} s, "
              f"boss at x{fl['boss_factor']}; expected length {src_play / pf + src_other / fl['other_factor'] + (fl['end_src'] - D.start[fl['boss_from_move']]) / fl['boss_factor'] + t['seconds'] + ed['end']['seconds']:.0f} s")
        labels = []
        for lb in fl["labels"]:
            src = D.t(f"{lb['after_move']}_settled") if "after_move" in lb else lb["src"]
            labels.append((src, lb["text"], lb["seconds"]))
        for i, (a, b, f, k0) in enumerate(runs):
            self.span(a, b, f, labels=[l for l in labels if a <= l[0] < b], move_line=True)
            if i % 25 == 0:
                print(f"  run {i}/{len(runs)}: move {k0}, {self.n_frames / FPS:.0f} s of output, {time.time() - t_start:.0f} s elapsed", flush=True)
        self.mark("whole run", self.out_t - t["seconds"])
        e = ed["end"]
        base = one_frame(D.video, fl["end_src"] - 0.1, W, H)
        im = self.card(base, e["lines"], [64, 50, 56], 0.10)
        for _ in range(int(e["seconds"] * FPS)):
            self.put(im)
        self.mark("end card", e["seconds"])
        self.enc.stdin.close()
        self.enc.wait()
        print(f"rendered {self.n_frames} frames = {self.n_frames / FPS:.1f} s in {time.time() - t_start:.0f} s")

    def span(self, a: float, b: float, speed: float, labels=None, out0=None, move_line: bool = False):
        n_out = int(round((b - a) / speed * FPS))
        i = 0
        if self.rui is not None:
            spd = f"x{self.D.game_speed * speed:g}"          # the real effective speed of this stretch (game speed x footage factor)
            for buf in decode(self.D.video, a, b - a, speed, R_VW, R_VH):
                if i >= n_out:
                    break
                self.put(self.rui.frame(Image.frombytes("RGB", (R_VW, R_VH), buf), a + i / FPS * speed, spd))
                last = (a + i / FPS * speed)
                i += 1
            while i < n_out:
                self.put(self.rui.frame(Image.frombytes("RGB", (R_VW, R_VH), buf), b, spd))
                i += 1
            return
        for buf in decode(self.D.video, a, b - a, speed, VW, VH):
            if i >= n_out:
                break
            vid = Image.frombytes("RGB", (VW, VH), buf)
            src_t = a + i / FPS * speed
            label = None
            if labels:
                out_t = i / FPS
                for src, text, secs in labels:
                    o = (src - a) / speed
                    if o <= out_t < o + secs:
                        label = text
            self.put(self.compose(vid, src_t, label=label, move_line=move_line))
            i += 1
        while i < n_out:           # decoder ended early: hold the last frame
            self.put(self.compose(vid, b, label=None, move_line=move_line))
            i += 1

    def mark(self, name: str, seconds: float):
        end = self.n_frames / FPS
        self.sections.append((name, round(end - seconds, 1), round(end, 1)))
        print(f"  {name}: {end - seconds:.1f}-{end:.1f} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edit", help="edit list JSON (default: the built-in one, written next to the output)")
    ap.add_argument("--out", help="default: recap_BLK00002.mp4, or full_BLK00002.mp4 with --full")
    ap.add_argument("--full", action="store_true", help="the whole run (plays at one speed, the rest faster) instead of the 60 s recap")
    ap.add_argument("--ui", choices=["sidepanel", "replay"], default="sidepanel", help="--full: the look: the side panel, or the replay viewer's top strip and timeline")
    ap.add_argument("--play-factor", type=float, help="--full: override the speed factor of the hands (edit list: full.play_factor)")
    ap.add_argument("--no-720", action="store_true")
    args = ap.parse_args()
    out = Path(args.out or str(SHOW / ("full_BLK00002.mp4" if args.full else "recap_BLK00002.mp4")))
    edit_path = Path(args.edit) if args.edit else out.with_suffix(".edit.json")
    if args.full and not args.edit:
        edit_path = out.with_suffix(".edit.json") if args.ui == "replay" else SHOW / "full_BLK00002.edit.json"       # one edit list for all full renders (variants differ by --play-factor)
    if edit_path.exists():
        ed = json.loads(edit_path.read_text(encoding="utf-8"))
        print(f"edit list: {edit_path}")
    else:
        ed = DEFAULT_FULL if args.full else DEFAULT_EDIT
        if args.full and args.ui == "replay":
            ed = dict(ed, ui="replay", full=dict(ed["full"], labels=[]))
        edit_path.write_text(json.dumps(ed, indent=1), encoding="utf-8")
        print(f"default edit list written to {edit_path}")
    if args.ui == "replay":
        ed["ui"] = "replay"
    D = Data(ed)
    r = Renderer(D, ed, out)
    if args.full:
        r.run_full(args.play_factor)
    else:
        r.run()
    if not args.no_720:
        p720 = out.with_name(out.stem + "_720p.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
                        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(p720)], check=True)
        print(f"{p720} {p720.stat().st_size / 2**20:.1f} MB")
    print(f"{out} {out.stat().st_size / 2**20:.1f} MB, {r.n_frames / FPS:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
