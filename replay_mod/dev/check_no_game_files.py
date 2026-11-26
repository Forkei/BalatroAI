"""Fails if anything in replay_mod/ looks like a copy of the game.

    python replay_mod/dev/check_no_game_files.py [--src vendor/balatro_src] [--lines 4]

Two checks:
  1. no art, sound, font, shader or save files (by extension) and no file bigger than 400 KB;
  2. no run of --lines consecutive source lines (whitespace and comments ignored) that also stands, in the same order,
     in a Lua file of the game's source (vendor/balatro_src). One-line coincidences (`end`, `return true`,
     `local ok, err = pcall(f)` ...) are ignored: a run only counts when at least half of its lines are substantive
     (12 characters or more after normalising).
Exit code 1 with the list of findings otherwise 0.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD = HERE.parent
ROOT = MOD.parent

ALLOWED_EXT = {".lua", ".json", ".md", ".py", ".txt", ".toml", ".bat", ".sh"}
ALLOWED_NAMES = {"LICENSE"}
MAX_BYTES = 400_000


def norm_lines(text: str):
    """(original line number, normalised text) of every non-blank, non-comment line"""
    out = []
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("--") or s.startswith("#"):
            continue
        s = re.sub(r"\s--.*$", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append((i, s))
    return out


def windows(lines, k):
    for j in range(len(lines) - k + 1):
        w = lines[j:j + k]
        text = "\n".join(t for _, t in w)
        subst = sum(1 for _, t in w if len(t) >= 12)
        if subst * 2 >= k:
            yield w[0][0], text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "vendor" / "balatro_src"))
    ap.add_argument("--lines", type=int, default=4)
    a = ap.parse_args()
    src = Path(a.src)
    bad = 0

    # 1. file types and sizes
    for p in sorted(MOD.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(MOD)
        if p.suffix.lower() not in ALLOWED_EXT and p.name not in ALLOWED_NAMES:
            print(f"FILE TYPE  {rel}: not a code / text file")
            bad += 1
        elif p.stat().st_size > MAX_BYTES:
            print(f"FILE SIZE  {rel}: {p.stat().st_size} bytes")
            bad += 1

    # 2. verbatim runs
    if not src.is_dir():
        print(f"no game source at {src}: only the file type check ran")
        return 1 if bad else 0
    index: dict[str, tuple[str, int]] = {}
    n_src = 0
    for f in sorted(src.rglob("*.lua")):
        n_src += 1
        lines = norm_lines(f.read_text(encoding="utf-8", errors="replace"))
        for ln, text in windows(lines, a.lines):
            index.setdefault(text, (str(f.relative_to(src)).replace("\\", "/"), ln))
    n_files = 0
    for p in sorted(MOD.rglob("*")):
        if p.is_dir() or p.suffix.lower() not in {".lua", ".py", ".md", ".json", ".toml"}:
            continue
        n_files += 1
        lines = norm_lines(p.read_text(encoding="utf-8", errors="replace"))
        for ln, text in windows(lines, a.lines):
            hit = index.get(text)
            if hit:
                print(f"VERBATIM   {p.relative_to(MOD)}:{ln} = {hit[0]}:{hit[1]} ({a.lines} lines)")
                bad += 1
    print(f"checked {n_files} files of replay_mod against {n_src} Lua files of the game source ({a.lines}-line runs): "
          f"{'FAILED, ' + str(bad) + ' findings' if bad else 'nothing found'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
