# Prior Art: Balatro Simulation & Reinforcement Learning — Research Report

*Research agent report, 2026-07-16. All repos verified via web search/fetch of GitHub, project sites, and secondary sources.*

---

## 1. Seed searchers / RNG reimplementations (the "Immolate family")

These projects prove the central technical premise of the project: **Balatro's RNG and item-generation pipeline has already been reimplemented bit-exactly outside Lua, multiple times, in C, C++, JS/WASM, and Python.**

### Immolate (SpectralPack / MathIsFun0)
- **URL:** https://github.com/SpectralPack/Immolate (redirects from github.com/MathIsFun0/Immolate; older prototype at https://github.com/MathIsFun0/Immolate-Old-Repo)
- **What it is:** OpenCL GPU seed searcher for Balatro. ~162 stars, 54 forks, last pushed April 2025. Primary language C (OpenCL kernels), with Python tooling and CMake.
- **Reimplementation depth:** Substantial. Per its documentation (`docs/DOCUMENTATION.md`), it implements the item-generation layer of the game: `nextShopItem()`, `nextPack()`, `nextJoker()` (with rarity/edition/stickers), `nextTarot()`, `nextPlanet()`, `nextSpectral()`, `nextTag()`, `nextBoss()`, pack-specific generators (`nextArcanaPack()`, `nextCelestialPack()`, etc.), card enhancements/seals/editions, voucher generation with activation tracking, deck selection (with deck-granted vouchers), stake configuration, and ante-based item locking/unlocking. **It does not simulate gameplay** (no scoring, no blind progression driven by play) — it deterministically replays the RNG queues a seed produces.
- **License: CC BY-NC-SA 4.0** (verified from the raw LICENSE file). This is a significant constraint: **NonCommercial + ShareAlike**. Direct porting of Immolate code would make the engine a derivative bound by NC-SA. Use as a *reference/spec* for clean-room reimplementation; its documented function semantics are a valuable specification.
- **CPU/CUDA versions:** No official CUDA version. Community forks fill the gap (below).

### TheSoul — online seed analyzer
- **URL:** https://github.com/SpectralPack/TheSoul (live at https://spectralpack.github.io/TheSoul/); JS source lineage at MathIsFun0/The-Soul (`immolate.js`)
- Immolate's engine compiled/ported to **WASM + JavaScript** for in-browser, ante-by-ante seed analysis (shows shop queues, packs, tags, vouchers, bosses per ante for any seed). Proof the RNG is portable and double-precision-stable across platforms.

### Ouija (OptimusPi)
- **URL:** https://github.com/OptimusPi/ouija — GPU (OpenCL, **not CUDA**) seed finder based on Immolate, with a config/filter UI. **MIT-labeled** (license compatibility with upstream CC BY-NC-SA Immolate questionable), v0.4.3 (June 2025), ~9 stars, low activity.

### balatro-seed-finder (izanagi1995)
- **URL:** https://github.com/izanagi1995/balatro-seed-finder — **CPU-bound C++** seed search engine, engine logic "mostly taken from TheSoul and Immolate." Custom filters in `/filters`; roadmap mentions AVX-512 SIMD. Small/young (5 stars, 8 commits). **Closest thing to an existing CPU C++ Balatro-RNG core**; demonstrates the Immolate logic ports cleanly to plain C++.

### Blueprint (miaklwalker)
- **URL:** https://github.com/miaklwalker/Blueprint (live: https://miaklwalker.github.io/Blueprint/) — **TypeScript** (98.9%) web seed analyzer with queue viewer and "seed maps," based on The-Soul `immolate.js`. 24 stars, 211 commits, active. A second independent-language port of the same RNG spec.

**Takeaway:** the RNG + item-generation layer (shop queues, packs, jokers, bosses, tags, vouchers) is a solved, multiply-ported problem. What none of the Immolate family does is *play the game* — no scoring pipeline, no joker effect execution, no blind/ante game loop.

---

## 2. RL environments / game-engine reimplementations

### jackdaw-balatro (TylerFlar) — closest prior art to our exact goal
- **URL:** https://github.com/TylerFlar/jackdaw-balatro
- **Claims:** "a **1:1 Python reimplementation** of the Balatro engine" built for RL research. **"Bit-exact 3-layer PRNG (matches LuaJIT 2.1)"** — pseudohash + pseudoseed + LuaJIT Tausworthe, reproduced exactly in Python. All **150 joker effects** (`jokers.py`), shop mechanics (population, buy/sell/reroll), a **14-phase scoring pipeline**, seeded init and full-run simulation, ~30 deterministic sim modules, Gymnasium-style env.
- **Validation:** ~250 validation scenarios plus a **validation bridge that plays the identical interface against real Balatro via BalatroBot** — exactly the fidelity-testing methodology we want. Python 3.12+.
- **Status:** MIT license, 127 commits, tiny adoption (4 stars). No published steps/sec or RL results. Coverage of consumables/vouchers/bosses/stakes not fully enumerated in the README — needs a code audit before relying on it.
- **Relevance:** even if not adopted wholesale, its PRNG module and validation-scenario corpus are directly reusable/portable (MIT).

### balatro-rl (taggarttufte) — the most complete documented RL attempt
- **URL:** https://github.com/taggarttufte/balatro-rl
- PPO agent; versions 1–3 drove the **live game via a Lua mod + IPC at ~14 steps/sec**; versions 4–8 switched to a **pure-Python full-ruleset reimplementation at ~1,500 steps/sec** (validating the "reimplement for speed" thesis, and showing Python is still far from "thousands of games/sec"). 496 passing tests across joker behavior, scoring, boss blinds, consumables, transitions.
- **Results (concluded April 2026):** peak **2.35% win rate** on full 8-ante runs (humans ~70%; random <0.01%). 434-dim observation, hierarchical action space (intent + 218 card-subset combos). Six reward-shaping experiments and a 5.5x network-scaling test all plateaued — the author concludes **shaped-reward PPO cannot discover Balatro's multi-step coordinated strategies** and recommends AlphaZero-style MCTS with lookahead over shop sequences, curriculum, or imitation bootstrapping. No explicit OSS license ("research/educational purposes").

### balatro-rs (evanofslack)
- **URL:** https://github.com/evanofslack/balatro-rs — "balatro **(lite)** game engine and move generator" in **Rust** with Python bindings (PyO3), Gymnasium-compatible env, exhaustive legal-move generation, TUI client, Q-learning example. On crates.io (`balatro-rs`). Deliberately a *subset* of the rules, not seed-compatible. **No license file** (all-rights-reserved by default — architectural reference only, no code reuse). 11 stars, pushed as recently as July 16, 2026 — actively developed.

### balatro-gym (cassiusfive)
- **URL:** https://github.com/cassiusfive/balatro-gym — Gymnasium env for Balatro v1.0.0, Python, MIT, 40 stars. Observation/action/reward docs all "WIP"; partial implementation. Not a serious base.

### python-balatro (pjpuzzler)
- **URL:** https://github.com/pjpuzzler/python-balatro — Python implementation of core mechanics for ML experimentation. Explicitly **not 1:1** and **seeds incompatible with the real game**. 111 commits, 4 stars, WIP.

### Bots driving the real game
- **BalatroBot (coder org):** https://github.com/coder/balatrobot — see report 01. The standard "ground truth" harness — jackdaw uses it for validation; BalatroLLM/BalatroBench are built on it.
- **proj-airi/game-playing-ai-balatro:** CV (YOLO/RapidOCR) + LLM plays from pixels. Orthogonal.
- **CzJLee/Balatro-AI:** SB3 learning project; hobby-scale, no strong results.

---

## 3. Balatro's RNG internals — feasibility of bit-exact reproduction

Best public write-up: **"Randomness in Balatro"** by Rennsax — https://rennsax.com/posts/balatro-pseudorandom/. Also https://balatrowiki.org/w/Seed.

Three layers:

1. **`pseudohash(str)`** — string → float in [0,1), iterating **backwards** over the string:
   `num = ((1.1239285023 / num) * string.byte(str, i) * math.pi + math.pi * i) % 1`
2. **`pseudoseed(key)`** — per-key persistent stream stored in `G.GAME.pseudorandom[key]`:
   `_pseed = math.abs(tonumber(string.format("%.13f", (2.134453429141 + _pseed * 1.72431234) % 1)))`
   returned value = `(_pseed + pseudohash(seed)) / 2`. The **`string.format("%.13f")` round-trip is part of the algorithm** — reimplementations must replicate this 13-decimal rounding exactly.
3. **`math.randomseed(x)` / `math.random`** — LuaJIT 2.1's **Tausworthe (LFSR) PRNG, period 2^223**. Deterministic across platforms; seeding converts the double into 4x64-bit LFSR state (LuaJIT `lj_prng.c`).

**Feasibility verdict: proven, repeatedly.** Immolate (C/OpenCL), TheSoul (JS/WASM), Blueprint (TypeScript), balatro-seed-finder (C++), jackdaw-balatro (Python) all reproduce identical per-seed outcomes verified against the live game. Requirements: strict IEEE-754 double semantics (no `-ffast-math`, careful with FMA contraction), exact `%.13f` formatting semantics, exact `math.pi` double, LuaJIT-Tausworthe port. Known quirk to replicate deliberately: **pseudohash can underflow to NaN on certain long key strings** (e.g. Erratic-deck keys like `"erraticXEQH7CP9"`), after which `math.random` degenerates — a faithful sim must reproduce this.

---

## 4. Published RL / LLM results on Balatro

- **BalatroBench** (coder org): https://balatrobench.com/ · https://github.com/coder/balatrobench (MIT, v1.4.0 Jan 2026) · data on Kaggle (`s1m0n38/balatrobench`) · runner: **BalatroLLM**. Methodology: fixed seeds AAAAA–EEEEE, 3 plays/seed, Red deck, default stake, tool-calling LLMs via BalatroBot; metrics = avg rounds reached, tool-call validity, tokens, latency, cost. Per Gigazine (Feb 2026): **gemini-3-pro-preview cleared the final round (24, i.e., beating ante 8) in 9/15 runs**; weak models died in round 1. Frontier LLMs can already *win* at White Stake — a meaningful bar for an RL agent.
- **No peer-reviewed paper specifically on Balatro RL exists on arXiv** as of July 2026 — the field is blogs/repos only. Publication opportunity.
- **taggarttufte/balatro-rl** (above) is the most rigorous public RL result: PPO peaks at **2.35% win rate**; conclusion: Balatro needs search (MCTS/AlphaZero-style), curriculum, or imitation — not vanilla PPO.

---

## 5. Full-game clones & the modding ecosystem

- **Game source is trivially accessible:** Balatro is Lua/LÖVE packed in the exe (~**30,000 lines of Lua** excluding localization; most gameplay logic in a ~4,700-line `card.lua` plus large `functions/*.lua`). The legitimate path: read your own purchased copy's source as the reference spec (we have it in `vendor/balatro_src/`); clean-room reimplement, don't copy.
- **balamod** (https://github.com/balamod/balamod, Rust core **balalib**): modloader/injector/decompiler. **Steamodded/smods** is the dominant modding framework and encodes community knowledge about scoring/effect ordering.
- **Clones:** No faithful open-source full reimplementation exists. **BalatroTUI** (Rust, GPL3, minimal), **balatro-gba** (C demake, accuracy-minded but hardware-constrained). Ortalab is a content mod, not a clone. No complete web clone found.

---

## 6. Size of the 1:1 surface (effort quantification)

From balatrowiki.org / Fandom Collection pages:

| Content | Count |
|---|---|
| Jokers | **150** (105 base + 45 unlockable) |
| Tarot cards | 22 |
| Planet cards | 12 |
| Spectral cards | 18 |
| Vouchers | 32 (16 base + 16 upgrades) |
| Tags | 24 |
| Boss Blinds | ~30 (incl. 5 finisher bosses) |
| Decks | 15 |
| Stakes | 8 |
| Enhancements / Seals / Editions | 8 / 4 / 5 (incl. base) |
| Booster pack types | 5 families x sizes |
| Hand types | 12 (incl. secret hands) |
| Challenges | 20 |

jackdaw's structuring (30 sim modules, 14-phase scoring pipeline, 150 joker effects in one module, ~250 validation scenarios) suggests a faithful port is roughly a **10–25k-line engine** in a compiled language.

---

## Feasibility assessment

**A 1:1 headless reimplementation is realistic and substantially de-risked by prior art — but nobody has finished a fast, compiled, seed-compatible, full-gameplay engine. That slot is open.**

- **RNG fidelity: solved.** (And independently verified locally — see `tools/rng_parity/`.)
- **Item generation: solved as a spec** (Immolate docs = algorithm + oracle).
- **Genuinely hard parts, in order:**
  1. **Scoring/effect ordering** — chips→mult→joker trigger sequence, per-card vs per-hand effects, retriggers (Seltzer/Sock and Buskin/red seals/Hack), copying (Blueprint/Brainstorm) with position interaction, editions (polychrome after mult), Lucky/probability effects consuming RNG calls, boss debuffs. Budget ~250-500 scenario tests like prior art did.
  2. **RNG call-order coupling:** gameplay events consume the same per-key streams — one missed/extra RNG call desyncs everything downstream. Seed-level replay tests against the real game (via BalatroBot) are the only reliable guard.
  3. **Long tail of 150 jokers x interactions** — ~60% are simple +chips/+mult/xmult; the last ~30 are stateful/positional and each needs scenario tests.
- **Performance:** Python tops out ~1.5k steps/sec; a Rust/C++ engine should reach thousands of games/sec per core; the Immolate lineage shows the RNG layer even vectorizes to GPU.
- **Reusable assets:** jackdaw-balatro (MIT: PRNG port, validation scenarios, BalatroBot bridge pattern), balatro-seed-finder (C++ RNG/item-gen), BalatroBot (ground-truth harness), Immolate docs (item-gen spec), Steamodded source knowledge, our extracted Lua as canonical reference. Licensing watch-outs: Immolate CC BY-NC-SA; balatro-rs no license; game Lua proprietary — clean-room from reading, don't copy.

**Sources:** [Immolate](https://github.com/SpectralPack/Immolate) · [Immolate docs](https://github.com/SpectralPack/Immolate/blob/main/docs/DOCUMENTATION.md) · [TheSoul](https://github.com/SpectralPack/TheSoul) · [Ouija](https://github.com/OptimusPi/ouija) · [balatro-seed-finder](https://github.com/izanagi1995/balatro-seed-finder) · [Blueprint](https://github.com/miaklwalker/Blueprint) · [jackdaw-balatro](https://github.com/TylerFlar/jackdaw-balatro) · [balatro-rl](https://github.com/taggarttufte/balatro-rl) · [balatro-rs](https://github.com/evanofslack/balatro-rs) · [balatro-gym](https://github.com/cassiusfive/balatro-gym) · [python-balatro](https://github.com/pjpuzzler/python-balatro) · [BalatroBot](https://github.com/coder/balatrobot) · [BalatroBench](https://balatrobench.com/) · [Gigazine on BalatroBench](https://gigazine.net/gsc_news/en/20260213-balatrobench/) · [Rennsax: Randomness in Balatro](https://rennsax.com/posts/balatro-pseudorandom/) · [Balatro Wiki: Seed](https://balatrowiki.org/w/Seed) · [balamod](https://github.com/balamod/balamod) · [Steamodded](https://github.com/Steamodded/smods) · [BalatroTUI](https://github.com/Passeriform/BalatroTUI) · [balatro-gba](https://github.com/GBALATRO/balatro-gba) · [debug.blog](https://debug.blog/lurk-balatro/)
