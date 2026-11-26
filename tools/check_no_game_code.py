"""Fails if any text file of this repository holds a copy of the game's Lua source.

    BALATRO_SRC=/path/to/extracted/game python tools/check_no_game_code.py [--src DIR] [--lines 4] [--long 70]

The game source is never part of this repository; contributors run this check before a commit
to make sure no copied game code slipped in.

  1. every run of --lines consecutive code lines (whitespace and Lua comments ignored) that also
     stands, in the same order, in a Lua file of the game. A run only counts when at least half of
     its lines are substantive (12 characters or more once normalised). Files are compared with
     their comment markers (`//`, `--`, `#`, `*`) removed from the front of each line, so game code
     quoted inside a Rust or Python comment is found as well;
  2. (informational) single lines of --long characters or more that appear verbatim in the game.

Exit code 1 when check 1 finds anything.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "target", "__pycache__", ".venv", "node_modules"}
BINARY_EXT = {".png", ".jpg", ".gif", ".zip", ".gz", ".npz", ".pt", ".so", ".dll", ".pyd", ".ico"}
LEAD = re.compile(r"^(?:(?:///?!?|--+(?:\[\[)?|#+|\*+|\"\"\")\s*)+")


def norm_game(text: str):
    out = []
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("--"):
            continue
        s = re.sub(r"\s--.*$", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append((i, s))
    return out


def norm_other(text: str):
    out = []
    for i, raw in enumerate(text.splitlines(), 1):
        s = LEAD.sub("", raw.strip())
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append((i, s))
    return out


def windows(lines, k):
    for j in range(len(lines) - k + 1):
        w = lines[j:j + k]
        if sum(1 for _, t in w if len(t) >= 12) * 2 >= k:
            yield w[0][0], "\n".join(t for _, t in w)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("BALATRO_SRC", ""))
    ap.add_argument("--lines", type=int, default=4)
    ap.add_argument("--long", type=int, default=70)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    src = Path(a.src) if a.src else None
    if not src or not src.is_dir():
        print("set BALATRO_SRC or pass --src: the directory of the extracted game Lua source")
        return 2
    root = Path(a.root)
    index: dict[str, tuple[str, int]] = {}
    longs: dict[str, tuple[str, int]] = {}
    n_src = 0
    for f in sorted(src.rglob("*.lua")):
        n_src += 1
        rel = str(f.relative_to(src)).replace("\\", "/")
        lines = norm_game(f.read_text(encoding="utf-8", errors="replace"))
        for ln, text in windows(lines, a.lines):
            index.setdefault(text, (rel, ln))
        for ln, t in lines:
            if len(t) >= a.long:
                longs.setdefault(t, (rel, ln))
    bad = 0
    info = 0
    n_files = 0
    for p in sorted(root.rglob("*")):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts) or p.name.startswith("LICENSE"):
            continue
        if p.suffix.lower() in BINARY_EXT:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        n_files += 1
        rel = p.relative_to(root)
        lines = norm_other(text)
        for ln, w in windows(lines, a.lines):
            hit = index.get(w)
            if hit:
                print(f"VERBATIM {rel}:{ln} = {hit[0]}:{hit[1]} ({a.lines} lines)")
                bad += 1
        for ln, t in lines:
            if len(t) >= a.long and t in longs:
                print(f"long line {rel}:{ln} = {longs[t][0]}:{longs[t][1]}")
                info += 1
    print(f"checked {n_files} text files against {n_src} game Lua files ({a.lines}-line runs): "
          f"{'FAILED, ' + str(bad) + ' findings' if bad else 'nothing found'}; {info} informational long-line matches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
