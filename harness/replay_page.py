"""replay_page.py -- turn a timed full recording (replay_view.py --page-capture DIR) into the files of the interactive page:
one MP4 per ante and a timeline.json that says, for every move, when in its ante's video the move starts and when its
animation has settled.

    python harness/replay_page.py CAPTURE_DIR REPLAY_DIR PAGE_DIR

CAPTURE_DIR holds full.mp4 and capture.json (the wall-clock start / settle time of every move, and the wall time at which
the mod drew a white flash over the whole window). The flash is found in the video (first white frame), which ties the
recorder's wall clock to the video clock; the segments are cut from there. Output in PAGE_DIR: ante1.mp4 ... anteN.mp4
(H.264, 1280x720, yuv420p, faststart, a key frame every 0.5 s so the page can seek to a move start, each under 15 MB),
timeline.json, a copy of replay.json.

timeline.json: {segments: [{ante, file, first_move, last_move, duration, moves: [{i, start, settled}]}], ...} with all times in
seconds INSIDE that segment's video; `moves_by_index` gives [segment index, start, settled] for a move number.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

FPS = 30


def find_flash(video: Path) -> float:
    """Video time (s) of the first white frame (the flash the mod draws)."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={FPS},scale=64:36,format=gray", "-f",
                          "rawvideo", "-"], stdout=subprocess.PIPE)
    n, prev = 0, 0.0
    size = 64 * 36
    first = None
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        mean = sum(buf) / size
        if first is None and mean > 235 and prev < 200:
            first = n
            p.kill()
            break
        prev = mean
        n += 1
    if first is None:
        raise SystemExit("no flash found in the video")
    return first / FPS


def encode(src: Path, t0: float, dur: float, dst: Path, crf: int = 26) -> int:
    while True:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{dur:.3f}", "-an",
                        "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                        "-maxrate", "4M", "-bufsize", "8M", "-pix_fmt", "yuv420p", "-g", str(FPS // 2), "-movflags",
                        "+faststart", str(dst)], check=True)
        size = dst.stat().st_size
        if size < 14.5 * 2**20 or crf >= 38:
            return size
        crf += 3


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    cap_dir, rep_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cap = json.loads((cap_dir / "capture.json").read_text(encoding="utf-8"))
    rep = json.loads((Path(rep_dir) / "replay.json").read_text(encoding="utf-8"))
    video = cap_dir / "full.mp4"
    out.mkdir(parents=True, exist_ok=True)
    t_flash_v = find_flash(video)
    off = t_flash_v - (cap["flash_sent"] + 0.03)           # video time = wall time + off
    vt = lambda w: w + off                                  # noqa: E731
    rows = {r["i"]: r for r in cap["moves"]}
    N = len(rep["moves"])
    stop_v = vt(cap["stop"])
    print(f"flash at video {t_flash_v:.2f}s; first move starts at {vt(rows[1]['start']):.2f}s; last settles at {vt(rows[N]['settled']):.2f}s")
    segs, by_index = [], {}
    bands = rep["ante_bands"]
    total = 0
    for si, b in enumerate(bands):
        first, last = b["s"] + 1, b["e"]
        if last < first:
            continue
        t0 = vt(rows[first]["start"]) - (0.5 if si == 0 else 0.0)
        t1 = vt(rows[last + 1]["start"]) if last < N else min(stop_v, vt(rows[N]["settled"]) + 5.0)
        name = f"ante{b['a']}.mp4"
        size = encode(video, t0, t1 - t0, out / name)
        total += size
        moves = []
        for i in range(first, last + 1):
            r = rows[i]
            m = {"i": i, "start": round(vt(r["start"]) - t0, 3), "settled": round(vt(r["settled"]) - t0, 3)}
            moves.append(m)
            by_index[str(i)] = [len(segs), m["start"], m["settled"]]
        segs.append({"ante": b["a"], "file": name, "first_move": first, "last_move": last, "duration": round(t1 - t0, 3),
                     "bytes": size, "moves": moves})
        print(f"  {name}: moves {first}-{last}, {t1 - t0:.1f}s, {size / 2**20:.1f} MB")
    tl = {"schema": "balatro-page-timeline/1", "seed": rep["header"]["seed"], "deck": rep["header"]["deck"],
          "stake": rep["header"]["stake"], "result": rep["header"]["result"], "game_speed": cap["gamespeed"],
          "video": {"width": 1280, "height": 720, "fps": FPS, "codec": "h264 yuv420p faststart"},
          "note": "times in seconds inside the segment's video: `start` = the move's first bridge call is sent, `settled` = its animation is over "
                  "and the position matches the recording",
          "segments": segs, "moves_by_index": by_index}
    (out / "timeline.json").write_text(json.dumps(tl, indent=1), encoding="utf-8")
    shutil.copy(Path(rep_dir) / "replay.json", out / "replay.json")
    total_all = sum(p.stat().st_size for p in out.iterdir())
    print(f"total {total_all / 2**20:.1f} MB in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
