"""Copy a replay folder into a headless test directory (BASE/BalatroReplays/NAME), optionally with its snapshots
inflated (the game writes them deflated; the standalone LuaJIT of the headless tests has no inflate, and the game's own
reader accepts an uncompressed save that starts with `return`).

    python prep_headless_replay.py SRC_DIR BASE [--snaps] [--name NAME]
"""
import argparse
import shutil
import zlib
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("base")
    ap.add_argument("--snaps", action="store_true")
    ap.add_argument("--name")
    a = ap.parse_args()
    src = Path(a.src)
    dst = Path(a.base) / "BalatroReplays" / (a.name or src.name)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy(src / "replay.json", dst / "replay.json")
    n = 0
    if a.snaps and (src / "snaps").is_dir():
        (dst / "snaps").mkdir()
        for p in sorted((src / "snaps").glob("*.jkr")):
            raw = p.read_bytes()
            if raw[:6] != b"return":
                raw = zlib.decompress(raw, -15)
            (dst / "snaps" / p.name).write_bytes(raw)
            n += 1
    print(f"{dst}: replay.json + {n} snapshots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
