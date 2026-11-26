"""Bit-exact Python reimplementation of Balatro's RNG chain.

Chain (see vendor/balatro_src/functions/misc_functions.lua:279-320):
  pseudohash(str)  -- pure IEEE-754 double arithmetic
  pseudoseed(key)  -- per-key stream state, advanced via %.13f-rounded map
  pseudorandom     -- math.randomseed(pseudoseed(key)); math.random(...)

math.random is LuaJIT 2.1's built-in Tausworthe TW223 PRNG (lj_prng.c /
lib_math.c). Balatro never overrides it.
"""

import math

MASK64 = (1 << 64) - 1


def pseudohash(s: str) -> float:
    num = 1.0
    for i in range(len(s), 0, -1):
        num = ((1.1239285023 / num) * ord(s[i - 1]) * math.pi + math.pi * i) % 1.0
    return num


def round13(x: float) -> float:
    """Lua's tonumber(string.format('%.13f', x)) — C printf rounding."""
    return float(f"{x:.13f}")


class PseudoSeedStream:
    """Balatro's per-key RNG stream (misc_functions.lua:298-313)."""

    def __init__(self, key: str, run_seed: str):
        self.state = pseudohash(key + run_seed)
        self.hashed_seed = pseudohash(run_seed)

    def next(self) -> float:
        self.state = abs(round13((2.134453429141 + self.state * 1.72431234) % 1.0))
        return (self.state + self.hashed_seed) / 2.0


class LuaJITRandom:
    """LuaJIT 2.1 math.randomseed/math.random (TW223 Tausworthe PRNG)."""

    _PARAMS = ((63, 31, 18), (58, 19, 28), (55, 24, 7), (47, 21, 8))

    def __init__(self, seed: float):
        self.u = [0, 0, 0, 0]
        r = 0x11090601
        d = seed
        for i in range(4):
            m = 1 << (r & 255)
            r >>= 8
            d = d * 3.14159265358979323846 + 2.7182818284590452354
            bits = _double_to_u64(d)
            if bits < m:
                bits += m
            self.u[i] = bits & MASK64
        for _ in range(10):
            self._step()

    def _step(self) -> int:
        r = 0
        for i, (k, q, s) in enumerate(self._PARAMS):
            z = self.u[i]
            z = ((((z << q) & MASK64) ^ z) >> (k - s)) ^ (
                ((z & ((MASK64 << (64 - k)) & MASK64)) << s) & MASK64
            )
            r ^= z
            self.u[i] = z
        return r & MASK64

    def random(self) -> float:
        bits = (self._step() & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
        return _u64_to_double(bits) - 1.0

    def randint(self, lo: int, hi: int) -> int:
        d = self.random()
        return int(math.floor(d * (hi - lo + 1.0))) + lo


def _double_to_u64(d: float) -> int:
    import struct

    return struct.unpack("<Q", struct.pack("<d", d))[0]


def _u64_to_double(bits: int) -> float:
    import struct

    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def pseudorandom(seed_value: float) -> LuaJITRandom:
    return LuaJITRandom(seed_value)
