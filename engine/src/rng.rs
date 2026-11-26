//! Bit-exact port of Balatro's RNG chain.
//!
//! Reference: `vendor/balatro_src/functions/misc_functions.lua:279-320` and
//! LuaJIT 2.1 `lib_math.c`/`lj_prng.c` (math.randomseed / math.random — Balatro
//! never overrides them).
//!
//! Fidelity constraints:
//! - All float ops are plain IEEE-754 doubles with source-order associativity.
//!   Rust never auto-contracts to FMA, so no special handling is needed, but
//!   do NOT "simplify" arithmetic here — expression shape is part of the spec.
//! - Lua `%` is floored modulo: `x - (x/y).floor()*y`.
//! - The `%.13f` string round-trip in the stream update is part of the
//!   algorithm, not display formatting.
//! - NaN degeneration (pseudohash underflow on some long keys, e.g. Erratic
//!   deck keys) must propagate exactly like LuaJIT: format→parse keeps NaN,
//!   and randomseed(NaN) still seeds deterministically from the NaN bits.

use std::collections::HashMap;

/// Lua `x % 1` (floored modulo). Maps inf → NaN, keeps NaN, else [0,1).
#[inline]
fn fract_floored(x: f64) -> f64 {
    x - x.floor()
}

/// `pseudohash(str)` — misc_functions.lua:279.
pub fn pseudohash(s: &str) -> f64 {
    let bytes = s.as_bytes();
    let mut num = 1.0_f64;
    for i in (1..=bytes.len()).rev() {
        num = fract_floored(
            (1.1239285023 / num) * (bytes[i - 1] as f64) * std::f64::consts::PI
                + std::f64::consts::PI * (i as f64),
        );
    }
    num
}

/// Lua `tonumber(string.format("%.13f", x))`.
///
/// LuaJIT prints non-finite values as "nan"/"inf"/"-inf" and tonumber parses
/// them back (verified empirically), so non-finite values round-trip as-is.
pub fn round13(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.13}").parse().expect("f64 %.13f round-trip")
}

/// LuaJIT 2.1 `math.randomseed`/`math.random`: Tausworthe TW223 PRNG
/// (four 64-bit LFSR lanes, period ~2^223). Port of `lj_prng.c` +
/// `lib_math.c:random_seed`.
#[derive(Clone, Debug)]
pub struct LuaRandom {
    u: [u64; 4],
}

/// (k, q, s) per lane, from LJ's TW223_STEP.
const TW223: [(u32, u32, u32); 4] = [(63, 31, 18), (58, 19, 28), (55, 24, 7), (47, 21, 8)];

impl LuaRandom {
    /// `math.randomseed(d)`.
    pub fn new(seed: f64) -> Self {
        let mut u = [0u64; 4];
        let mut r: u32 = 0x11090601; // packed (64 - k[i]) constants
        let mut d = seed;
        for lane in &mut u {
            let m = 1u64 << (r & 255);
            r >>= 8;
            // lib_math.c uses literal 3.14159265358979323846 / 2.7182818284590452354;
            // both are exactly the f64 constants.
            d = d * std::f64::consts::PI + std::f64::consts::E;
            let mut bits = d.to_bits();
            if bits < m {
                bits += m; // ensure the top k[i] bits are non-zero
            }
            *lane = bits;
        }
        let mut prng = LuaRandom { u };
        for _ in 0..10 {
            prng.step();
        }
        prng
    }

    fn step(&mut self) -> u64 {
        let mut r = 0u64;
        for (lane, &(k, q, s)) in self.u.iter_mut().zip(&TW223) {
            let mut z = *lane;
            z = (((z << q) ^ z) >> (k - s)) ^ ((z & (u64::MAX << (64 - k))) << s);
            r ^= z;
            *lane = z;
        }
        r
    }

    /// `math.random()` → double in [0, 1).
    pub fn random(&mut self) -> f64 {
        let bits = (self.step() & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
        f64::from_bits(bits) - 1.0
    }

    /// `math.random(lo, hi)` → integer in [lo, hi].
    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        let d = self.random();
        (d * ((hi - lo) as f64 + 1.0)).floor() as i64 + lo
    }
}

/// Balatro's per-run RNG: named pseudoseed streams keyed by context string
/// (`G.GAME.pseudorandom` — misc_functions.lua:298-320).
/// Fidelity note: in the game, `pseudorandom` re-seeds the single global
/// `math.random` state, and a few call sites draw from that state *without*
/// re-seeding (e.g. `Card:get_id()` on Stone Cards draws
/// `-math.random(100, 1000000)`). We therefore keep one persistent global
/// generator here rather than constructing throwaway ones.
#[derive(Clone, Debug)]
pub struct BalatroRng {
    seed: String,
    hashed_seed: f64,
    streams: HashMap<String, f64>,
    global: LuaRandom,
    /// Preview mode (see [`BalatroRng::new_preview`]): every draw is a
    /// constant that neither reads nor advances any stream. Always `false`
    /// for a real run.
    preview: bool,
    /// Number of draws a preview-mode generator has been asked for
    /// (diagnostics: "did this preview depend on luck?"). Untouched in
    /// normal mode.
    preview_draws: u32,
}

/// The value every `random(key)` draw resolves to in preview mode: the
/// largest double the real generator can ever return, `1 - 2^-52`
/// (`math.random()` yields multiples of 2^-52 in [0, 1)). A threshold test
/// `random(key) < p` therefore "triggers" in preview mode only when
/// `p >= 1`, i.e. exactly when the real game triggers with certainty
/// (Oops! All 6s stacking) — the luck-free convention.
pub const PREVIEW_RANDOM: f64 = 1.0 - f64::EPSILON;

impl BalatroRng {
    /// `run_seed` is the 8-char game seed (e.g. "TESTSEED").
    pub fn new(run_seed: &str) -> Self {
        BalatroRng {
            seed: run_seed.to_string(),
            hashed_seed: pseudohash(run_seed),
            streams: HashMap::new(),
            // main.lua:31 seeds math.random at boot; any seeded call replaces
            // this before unseeded draws can occur in a run.
            global: LuaRandom::new(0.0),
            preview: false,
            preview_draws: 0,
        }
    }

    /// A deterministic, stateless RNG for score *previews*. It owns no
    /// stream state and no seed: every draw is a constant and nothing is
    /// ever read from or written to a real stream, so a preview can never
    /// consume or reveal the real RNG. Conventions per call shape:
    /// * `random(key)` (threshold draws, `< p`): [`PREVIEW_RANDOM`] — the
    ///   event does not trigger unless it is certain (`p >= 1`).
    /// * `randint(key, lo, hi)`: the floor midpoint `lo + (hi-lo)/2`;
    ///   [`BalatroRng::randint_f64`] gives the exact mean `(lo+hi)/2`.
    /// * `global_randint` / `reseed_global` / `pseudoseed`: constants /
    ///   no-ops (unreachable from scoring; defined for totality).
    pub fn new_preview() -> Self {
        BalatroRng {
            seed: String::new(),
            hashed_seed: 0.0,
            streams: HashMap::new(),
            global: LuaRandom { u: [0; 4] },
            preview: true,
            preview_draws: 0,
        }
    }

    /// Draws requested from a preview-mode generator so far (each one was
    /// answered with a luck-free constant). Zero means the previewed score
    /// does not depend on any RNG outcome.
    pub fn preview_draws(&self) -> u32 {
        self.preview_draws
    }

    /// Zero the preview draw counter (preview mode only; a no-op otherwise).
    #[inline]
    pub fn reset_preview_draws(&mut self) {
        self.preview_draws = 0;
    }

    /// True for a [`BalatroRng::new_preview`] generator.
    pub fn is_preview(&self) -> bool {
        self.preview
    }

    /// Every named stream and its current state value, sorted by name
    /// (`G.GAME.pseudorandom` minus the seed entries). Test support: the card-order
    /// parity test compares the full stream state with the oracle's.
    pub fn stream_states(&self) -> Vec<(String, f64)> {
        let mut v: Vec<(String, f64)> = self.streams.iter().map(|(k, x)| (k.clone(), *x)).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// Order-independent digest of the complete RNG state (run seed, every
    /// named stream, the global TW223 state). Two RNGs with equal digests
    /// produce identical futures; used by the preview tests to prove a
    /// preview never advances a stream.
    pub fn digest(&self) -> u64 {
        fn mix(mut h: u64, v: u64) -> u64 {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            h ^ (h >> 29)
        }
        let mut acc = 0xCBF2_9CE4_8422_2325u64;
        for b in self.seed.bytes() {
            acc = mix(acc, b as u64);
        }
        acc = mix(acc, self.hashed_seed.to_bits());
        for &w in &self.global.u {
            acc = mix(acc, w);
        }
        // Streams: commutative combination of per-entry hashes.
        let mut sum = 0u64;
        for (k, v) in &self.streams {
            let mut h = 0x84222325CBF29CE4u64;
            for b in k.bytes() {
                h = mix(h, b as u64);
            }
            h = mix(h, v.to_bits());
            sum = sum.wrapping_add(h);
        }
        mix(acc, sum)
    }

    /// The stored value of the named stream (`G.GAME.pseudorandom[key]`, the
    /// state `pseudoseed(key)` advances), `None` before the stream's first
    /// draw. Read-only; used by the parity tests to compare a stream with the
    /// oracle's after a sequence of actions.
    pub fn stream_value(&self, key: &str) -> Option<f64> {
        self.streams.get(key).copied()
    }

    /// `pseudorandom(key, lo, hi)` as an f64 (Misprint's `mult_mod`).
    /// Normal mode: exactly `randint(key, lo, hi) as f64`. Preview mode:
    /// the exact expectation `(lo + hi) / 2`.
    pub fn randint_f64(&mut self, key: &str, lo: i64, hi: i64) -> f64 {
        if self.preview {
            self.preview_draws += 1;
            return (lo + hi) as f64 / 2.0;
        }
        self.randint(key, lo, hi) as f64
    }

    /// An unseeded `math.random(lo, hi)` draw from the current global state
    /// (Stone Card `get_id`, `random_string`, ...).
    pub fn global_randint(&mut self, lo: i64, hi: i64) -> i64 {
        if self.preview {
            self.preview_draws += 1;
            return lo + (hi - lo) / 2;
        }
        self.global.randint(lo, hi)
    }

    /// `math.randomseed(pseudoseed(key))` without drawing — used by
    /// `pseudoshuffle`, which seeds once then draws many times.
    pub fn reseed_global(&mut self, key: &str) {
        if self.preview {
            return;
        }
        let s = self.pseudoseed(key);
        self.global = LuaRandom::new(s);
    }

    /// `pseudoseed(key)` — advances the named stream and returns the mixed seed.
    pub fn pseudoseed(&mut self, key: &str) -> f64 {
        if self.preview {
            return 0.0;
        }
        let state = self
            .streams
            .entry(key.to_string())
            .or_insert_with(|| pseudohash(&format!("{key}{}", self.seed)));
        *state = round13(fract_floored(2.134453429141 + *state * 1.72431234)).abs();
        (*state + self.hashed_seed) / 2.0
    }

    /// `pseudorandom(key)` → double in [0, 1). Re-seeds the global state.
    pub fn random(&mut self, key: &str) -> f64 {
        if self.preview {
            self.preview_draws += 1;
            return PREVIEW_RANDOM;
        }
        let s = self.pseudoseed(key);
        self.global = LuaRandom::new(s);
        self.global.random()
    }

    /// `pseudorandom(key, min, max)` → integer in [min, max]. Re-seeds the
    /// global state.
    pub fn randint(&mut self, key: &str, lo: i64, hi: i64) -> i64 {
        if self.preview {
            self.preview_draws += 1;
            return lo + (hi - lo) / 2;
        }
        let s = self.pseudoseed(key);
        self.global = LuaRandom::new(s);
        self.global.randint(lo, hi)
    }

    /// **Information-set determinization only — never used in normal play.**
    ///
    /// Replace the run seed with one derived from `seed` and clear every
    /// stream counter, so that all *future* pseudorandom draws (later
    /// shuffles, shop / booster generation, probabilistic joker & card
    /// effects such as Lucky cards) sample a fresh world instead of replaying
    /// the one true future a cloned `Game` still carries. Past state is
    /// already materialized and is untouched — only the future is resampled.
    ///
    /// This is what turns a naive clone (which would let a search *read* the
    /// true seeded future = cheating) into a valid sample from the agent's
    /// information set. See `Game::determinize`.
    pub fn reseed_for_determinization(&mut self, seed: u64) {
        // Charset matches the game's 8-char run seeds (A-Z0-9).
        const SEED_CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let mut z = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let mut s = String::with_capacity(8);
        for _ in 0..8 {
            s.push(SEED_CHARS[(next() % 36) as usize] as char);
        }
        self.seed = s;
        self.hashed_seed = pseudohash(&self.seed);
        self.streams.clear();
        self.global = LuaRandom::new(seed as f64);
    }
}
