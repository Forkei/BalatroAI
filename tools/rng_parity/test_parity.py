"""Compare balatro_rng.py against LuaJIT ground truth (ground_truth.lua output)."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from balatro_rng import LuaJITRandom, PseudoSeedStream, pseudohash

HERE = Path(__file__).parent


def main() -> int:
    lua_out = subprocess.run(
        ["luajit", str(HERE / "ground_truth.lua")], capture_output=True, text=True, check=True
    ).stdout

    failures = 0
    checks = 0
    rngs: dict[float, LuaJITRandom] = {}
    stream = PseudoSeedStream("shuf", "TESTSEED")

    for line in lua_out.strip().splitlines():
        parts = line.split("\t")
        kind = parts[0]
        checks += 1
        if kind == "pseudohash":
            got, want = pseudohash(parts[1]), float(parts[2])
        elif kind == "pseudoseed_step":
            got, want = stream.next(), float(parts[2])
        elif kind == "random":
            seed = float(parts[1])
            if int(parts[2]) == 1:
                rngs[seed] = LuaJITRandom(seed)
            got, want = rngs[seed].random(), float(parts[3])
        elif kind == "randint":
            got, want = float(LuaJITRandom(float(parts[1])).randint(1, 52)), float(parts[3])
        else:
            continue
        if got != want:
            failures += 1
            print(f"MISMATCH {line!r}: python={got!r} lua={want!r}")

    print(f"{checks - failures}/{checks} exact matches, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
