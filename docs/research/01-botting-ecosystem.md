# State of the Art: Programmatically Playing Balatro (as of July 2026)

*Research agent report, 2026-07-16.*

## Executive Summary

The ecosystem has consolidated around **coder/balatrobot** (a professionally maintained, actively developed JSON-RPC botting API, v1.5.2 June 2026) sitting on the standard modding stack (**Lovely Injector** + **Steamodded**). The original **besteon/balatrobot** is dead (last commit April 2024). True headless LÖVE is not a solved problem — everyone runs the real game with rendering minimized and game-speed multipliers instead, or abandons the real game entirely for pure-Python reimplementations (12,500x faster, per taggarttufte/balatro-rl). The game itself is still on **v1.0.1o** (Feb 24, 2025); the 1.1 update has slipped into "done when it's done" 2026 territory and has NOT yet shipped, so mod compatibility is currently stable — but 1.1 will likely break things when it lands.

---

## 1. Balatrobot lineage

### coder/balatrobot — the current standard (RECOMMENDED)
- **URL:** https://github.com/coder/balatrobot | Docs: https://coder.github.io/balatrobot/ | PyPI: `balatrobot`
- **Last activity:** v1.5.2 released **June 11, 2026**; 1,060 commits, 29 releases. Actively maintained by Coder (the coder.com company), with Discord community. This is a from-scratch successor, not a fork of besteon.
- **What it is:** Two parts: (1) a Lua mod (Steamodded) running inside the real game that serves a **JSON-RPC 2.0 API over HTTP** on `127.0.0.1:12346`; (2) a Python package/CLI (`uvx balatrobot serve`) that locates the game, injects the mod via lovely, launches, and manages the process.
- **API surface — actions (JSON-RPC methods):** `health`, `gamestate`, `rpc.discover` (OpenRPC spec), `menu`, `save`, `load`, `start` (deck/stake/seed), `select` (blind), `skip` (blind for tag), `play` (1–5 card indices), `discard`, `rearrange` (hand/jokers/consumables permutation), `cash_out`, `next_round`, `buy` (card/voucher/pack), `sell` (joker/consumable), `reroll`, `pack` (pick from booster or skip), `use` (consumable + targets), plus debug cheats `add` (spawn any card with seal/edition/enhancement) and `set` (money/chips/ante/round/hands/discards/shop), and `screenshot`. Errors: `INVALID_STATE (-32002)`, `NOT_ALLOWED (-32003)`, etc. State machine: `MENU → BLIND_SELECT → SELECTING_HAND → ROUND_EVAL → SHOP` (+ `SMODS_BOOSTER_OPENED`, `GAME_OVER`).
- **API surface — state:** Full `GameState` object: `state`, `round_num`, `ante_num`, `money`, `chips`, `deck`, `stake`, `seed`, `won`; card areas (`hand`, `jokers`, `consumables`, `cards` [full deck], `shop`, `vouchers`, `packs`, `pack`) each with count/limit/cards; `round` (hands_left, discards_left, reroll_cost, chips); `blinds` (SMALL/BIG/BOSS with status enum); `hands` (poker-hand levels). Every card: `id`, `key` (`H_A`, `j_blueprint`, `c_fool`, `v_telescope`, `p_arcana_mega_1`), `set`, `label`, `value`, `modifier` (seal/edition/enhancement/eternal/perishable/rental), `state` (debuff/hidden/highlight), `cost`. Full enums for 150 jokers, 22 tarots, 12 planets, 18 spectrals, 32 vouchers, 32 packs, 15 decks, 8 stakes.
- **Speed:** CLI flags `--headless` (minimal rendering), `--render-on-api` (renders only on API calls), `--gamespeed` (default 4x), `--fast` (10x preset), `--fps-cap` (default 60), `--animation-fps` (default 10), `--no-shaders`, audio off by default. Parallel instances via `--port` / `BALATROBOT_PORT` — its own test suite runs `pytest -n 6` against auto-spawned instances on random ports. Note: this is throttled-real-game speed, roughly seconds per action at best, not simulator speed. Linux still needs `DISPLAY`/`WAYLAND_DISPLAY` (no true null-graphics mode).
- **Version compatibility:** Balatro **1.0.1+** (works on current 1.0.1o), Lovely **0.8.0+**, Steamodded **1.0.0-beta-1221a+**, Python via uv 0.9.21+. Platforms: Windows/macOS (Steam), Linux via Proton (added v1.5.0, May 2026) and native LÖVE.
- **Ecosystem:** companion projects **coder/balatrollm** (https://github.com/coder/balatrollm, v1.1.1 Feb 2026 — LLM agent driving the API) and **BalatroBench** (https://balatrobench.com — LLM leaderboard measuring rounds reached, tool-call reliability, tokens, cost).

### besteon/balatrobot — the original (DEAD)
- **URL:** https://github.com/besteon/balatrobot
- **Last activity:** **April 28, 2024** (50 commits, 63 stars, 36 forks). Abandoned.
- **What it was:** Steamodded mod (tested against Steamodded 0.9.3, i.e., pre-1.0 API — will not load on current SMODS betas without porting) exposing ~20 socket actions (`select_blind`, `play_hand`, `rearrange_jokers`, `send_gamestate`, …), Lua-heavy with a thin Python client; you wrote your bot by editing `Bot.lua`. No finished bot included.
- **Verdict:** Historical interest only; incompatible with the current modding stack. coder/balatrobot supersedes it entirely.

---

## 2. Modding stack

### Lovely Injector
- **URL:** https://github.com/ethangreen-dev/lovely-injector
- **Current version:** **v0.9.0 (Jan 21, 2025)** — still latest as of mid-2026. Actively used everywhere; also distributed via Thunderstore.
- **How it works:** Runtime Lua injector for LÖVE games — on Windows it's a `version.dll` proxy dropped into the game directory; it intercepts Lua chunk loading and applies declarative patches (`lovely.toml`: regex/pattern/copy patches against named source files) at load time, no binary modification. v0.9 added zip-mod loading, recursive patch dirs, and injected-modules-as-patch-targets.

### Steamodded (SMODS)
- **URL:** https://github.com/Steamodded/smods
- **Current version:** **1.0.0-beta-1814a (June 14, 2026)**; releases roughly monthly (1620a Apr 2026, 1531 "zeebee" Apr 2026 added UI widgets, 1224a Feb 2026 introduced the "Better Calc" scoring rework which itself broke older mods).
- **How it works:** Mod loader/framework layered on lovely. Provides mod discovery (`%AppData%/Balatro/Mods`), lifecycle, and object APIs (`SMODS.Joker`, `SMODS.Edition`, hooks into scoring/game loop). Balatrobot registers as an SMODS mod and gets a game-loop hook to run its HTTP server + state serialization.

---

## 3. Headless LÖVE

**Bottom line: nobody runs Balatro truly headless; the practical SOTA is "windowed but throttled" or "don't run the game at all."**

- LÖVE supports `t.window = false` in `love.conf`, but Balatro's code assumes a graphics context (shaders, canvases, CardArea rendering is entangled with logic via `love.update`/`G.UPDATE`), so stubbing `love.graphics` requires substantial patching no public project has fully shipped.
- On Linux, the standard workaround is **xvfb** (virtual framebuffer) — balatrobot's docs implicitly require a display server (`DISPLAY`/`WAYLAND_DISPLAY` must be set). This containerizes fine (Docker + xvfb + Proton or native LÖVE) but still burns GPU/CPU on rendering.
- balatrobot's `--headless` / `--render-on-api` flags minimize draw work rather than eliminate the window; combined with `--gamespeed`/`--fast` (4–10x+) and `--animation-fps 10` this is the best available real-game throughput. Game speed is a Lua-side dt multiplier (the same mechanism as in-game speed options / speed mods), so higher multipliers are possible but risk animation/event-queue race bugs — balatrobot ships 4x default, 10x "fast" as tested envelopes.
- Curiosity: a Rust reimplementation of the LÖVE API rendering Balatro to a terminal exists (https://dev.to/4rh1t3ct0r/how-i-reimplemented-love2d-in-rust-to-play-balatro-in-a-terminal-2ag2) — proof the Lua logic can run on alternative backends, but not a bot platform.
- For real speed, projects reimplement the game: **taggarttufte/balatro-rl**'s pure-Python `balatro_sim` (full scoring loop + all 164 jokers, 496 tests) ran **~1,535 env steps/sec** vs ~0.12/sec through the live game — a ~12,500x speedup.

---

## 4. Other programmatic-play projects

| Project | URL | Activity | Approach | Notes |
|---|---|---|---|---|
| **taggarttufte/balatro-rl** | https://github.com/taggarttufte/balatro-rl | Concluded **Apr 2026** | PPO (SB3-style) on a **pure-Python reimplementation**; started on Lua-mod IPC (V1–V3), abandoned it for speed | Best documented RL attempt: 434-feature obs, hierarchical action head (intent + card-subset over 218 subsets), peak **2.35% win rate** vs ~70% human; post-mortem recommends MCTS+priors. The `balatro_sim/` package is arguably the best open state/action modeling reference. |
| **cassiusfive/balatro-gym** | https://github.com/cassiusfive/balatro-gym | 72 commits, 40 stars; obs/action docs still "WIP" | Gymnasium env (`gym.make("BalatroGym-v0")`), targets Balatro v1.0.0 | Partially complete; includes curriculum/expert-agent scripts. |
| **BalatRobot (KuranV)** | https://balatrobot.com/ , github.com/KuranV/BalatroRobot | Active 2026, v0.11.0 "preview" | Lua mod streams full state to disk every frame; Python agent: deterministic hand solver + Thompson-sampling shop + heuristic pack picks | Targets "ante 39" endless float-ceiling runs; playable bot not fully released yet. Name-collides with balatrobot but unrelated. |
| **coder/balatrollm + BalatroBench** | https://github.com/coder/balatrollm , https://balatrobench.com | v1.1.1 Feb 2026 | LLM plays via balatrobot JSON-RPC tool calls | Live leaderboard (rounds reached, tool-call validity, cost). Directly reusable harness for LLM agents. |
| **proj-airi/game-playing-ai-balatro** | https://github.com/proj-airi/game-playing-ai-balatro | Active | Screen-capture CV: YOLO11n detection + RapidOCR + LLM decisions + OS-level mouse automation | No mod required; slow and brittle by design; interesting only if you must avoid modding. |
| **Balatro MCP Server** | https://lobehub.com/mcp/abdelrahmanelmughrabi-balatro-mcp-server | 2025–26 | Lua mod dumps state JSON on F1; Python MCP server lets Claude read state and recommend moves | Advisory only (no action execution). |
| **CzJLee/Balatro-AI** | https://github.com/CzJLee/Balatro-AI | 7 commits, early-stage | SB3 RL over lovely+Steamodded+balatrobot | Stalled prototype. |
| **BenjaminHinchliff/csc470-balatrobot** | https://github.com/BenjaminHinchliff/csc470-balatrobot | Coursework (Cal Poly) | Agent experiments on balatrobot | Academic one-off. |
| **Sarenard/BalatroBot** | https://github.com/Sarenard/BalatroBot | Hobby | Discord bot reimplementing Balatro play in chat | Not the real game. |
| **Balatro University (YouTube @drspectred)** | https://www.youtube.com/@drspectred | Ongoing channel | Strategy/education videos; AI-bot YouTube videos exist (e.g., "I Trained an AI to Play Balatro", Dec 2025; "We Trained an AI to Always Win at Balatro", Mar 2026) | **No public code found** tied to Balatro University itself; the Dec-2025 RL video used lovely-injector + Stable-Baselines3. |
| **awesome-balatro** | https://github.com/jie65535/awesome-balatro | Maintained list | Index of mods/tools | Good discovery resource. |

---

## 5. Balatro version history (mid-2026)

- **Current desktop version: 1.0.1o** (Feb 24, 2025, "Friends of Jimbo 4"). The 1.0.1g/m/n/o line (Aug 2024–Feb 2025) was cosmetic crossover content — it did not break the modding stack.
- **1.1** ("new ideas and strategies," free on all platforms) was pushed into 2026 with **no release date committed; not released as of July 2026** (sources: balatrohq.com/news/latest-updates/, balatrowiki.org/w/Updates). A Switch 2 Edition and a 1.0.1f-line console balance patch exist but don't affect PC modding.
- **Implication:** the mod ecosystem has had ~17 months of a frozen game binary — everything above currently works together. Expect breakage churn when 1.1 lands (Steamodded will need updating first, balatrobot second; both teams are active, so lag will likely be weeks, not months). More immediate churn risk is Steamodded's own beta line (e.g., the beta-1224a calc rework broke mods in Feb 2026).

---

## Recommendations

**(a) Real-game evaluation harness: use coder/balatrobot.** It is unambiguously the most viable: actively maintained (June 2026 release), pip/uv-installable, typed JSON-RPC API with OpenRPC discovery, seeded runs, save/load, debug `add`/`set` for scenario construction, screenshots, parallel instances on separate ports, Linux/Proton support for CI containers (with xvfb), and speed knobs (4–10x, render-on-API). Its LLM harness (balatrollm) and public benchmark (BalatroBench) mean evaluation methodology already exists to copy. Constraint to plan around: ~real-time-divided-by-10 at best, so use it for *evaluation* (hundreds of runs), not RL training (millions of steps).

**(b) State/action modeling reference: coder/balatrobot's GameState schema + taggarttufte/balatro-rl.** The balatrobot API reference (https://coder.github.io/balatrobot/latest/api/, machine-readable at `/latest/llms-full.txt`) is the cleanest normative spec of Balatro's state machine, card keys, enums, and legal-action constraints per state. For learning-oriented encodings (feature vectors, hierarchical action heads over card subsets, reward shaping) and a fast training substrate, taggarttufte/balatro-rl's `balatro_sim` plus its post-mortem is the best prior art; the pragmatic architecture is: train against a Python reimplementation (or write your own validated against balatrobot's real-game state via seeded run replay), evaluate on the real game through balatrobot.

Sources: [coder/balatrobot](https://github.com/coder/balatrobot), [BalatroBot docs](https://coder.github.io/balatrobot/latest/), [API reference](https://coder.github.io/balatrobot/latest/api/), [besteon/balatrobot](https://github.com/besteon/balatrobot), [lovely-injector releases](https://github.com/ethangreen-dev/lovely-injector/releases), [Steamodded releases](https://github.com/Steamodded/smods/releases), [balatro-rl](https://github.com/taggarttufte/balatro-rl), [balatro-gym](https://github.com/cassiusfive/balatro-gym), [balatrollm](https://github.com/coder/balatrollm), [BalatroBench](https://balatrobench.com/), [BalatRobot](https://balatrobot.com/), [proj-airi CV+LLM](https://github.com/proj-airi/game-playing-ai-balatro), [Balatro wiki Updates](https://balatrowiki.org/w/Updates), [Balatro HQ 1.1 status](https://balatrohq.com/news/latest-updates/), [LÖVE headless forum](https://love2d.org/forums/viewtopic.php?t=82233), [LÖVE-in-Rust terminal Balatro](https://dev.to/4rh1t3ct0r/how-i-reimplemented-love2d-in-rust-to-play-balatro-in-a-terminal-2ag2)
