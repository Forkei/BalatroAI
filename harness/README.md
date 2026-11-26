# harness: driving the real game

Scripts that talk to the real Balatro (v1.0.1o, Steam) over a JSON-RPC API, to compare the engine with the shipped
game, to watch the net play in it, and to record and play back runs. You need your own copy of the game; nothing of it
is in this repository.

Most of the fidelity work does not need any of this: the oracle tests run the game's own Lua code headless
(`tools/headless_oracle/`, see the top-level README). The harness is the last rung, the check against the game as
shipped (Steamodded, lovely, the bridge mod), which is not identical to vanilla (see "Known differences").

## What you need

| Component | Version used | Notes |
|---|---|---|
| Balatro (Steam) | 1.0.1o | |
| lovely-injector | 0.9.0 | `version.dll` next to the game executable |
| Steamodded | 1.0.0-beta-1814a | in `%AppData%\Balatro\Mods\smods` |
| balatrobot (upstream mod, MIT, by Coder) | 1.5.2 | <https://github.com/coder/balatrobot>; not included here |

balatrobot serves the game as JSON-RPC 2.0 over HTTP (`health`, `gamestate`, `start`, `select`, `play`, `discard`,
`buy`, `sell`, `use`, `pack`, `rearrange`, `save`, `load`, ...). `example.py` is a stdlib-only client.

The scripts here were written against a balatrobot with a few extra endpoints that are not part of upstream 1.5.2 and
are not included in this repository (`profile`: switch profile slot / Unlock All; `reroll_boss`; `buy_and_use`). The
parts that need them will not run against a stock balatrobot. The standalone replay viewer in `../replay_mod/` needs only Steamodded.

## Scripts

| File | What it does |
|---|---|
| `example.py` | minimal client: health, menu, seeded start, select a blind, read the hand |
| `replay_cert.py` | replay-parity certification: the real game and the engine (`engine/examples/replay_cli.rs`) get identical actions and the full state is diffed after every action (blinds, shop, packs, skips, sells, wins) |
| `CERT_REPORT.md` | the report of the first certification campaign |
| `oracle_lockstep.py` | replay the moves of a recorded real run through the engine and through the real game's code under LuaJIT (`tools/headless_oracle/replay_actions.lua`) and print the first differing state; settles "engine bug or shipped-game quirk" |
| `flint_probe.py` | checks that the live game halves at The Flint (see below) |
| `watch_play.py` | watch a trained net play a run in the real game, one move per key press (`--dry-run` plays it on the engine only) |
| `export_run.py`, `viewer/run_inspector.html` | play one run on the engine and write every player-visible state to a JSON file that the inspector page steps through |
| `replay_record.py`, `replay_view.py`, `replay_lib.py`, `replay_selftest.py`, `mod_patches/replay_view.lua`, `mod_patches/endpoints/replay.lua` | prototype of an in-game replay viewer built on balatrobot: record a run as the exact bridge calls plus game snapshots, play it back inside the game with an overlay and video-player controls |
| `replay_page.py`, `recap_cut.py` | turn a timed capture of such a replay into per-ante videos or an offline recap video (needs ffmpeg and Pillow) |
| `mod_patches/flint_shim.lua` | the one patch the shipped game needs to match vanilla (below) |

Running one of the real-game scripts: start the game with the bridge mod (for example
`uvx balatrobot@1.5.2 serve --fast --no-audio`), then run the script with the Python environment of `engine-py`
(`python harness/watch_play.py --help`). Build the engine side first: `cargo build --release --example replay_cli` in
`engine/`; `watch_play.py` and `replay_cert.py` find it there, or take `REPLAY_CLI=<path>`.

The in-game replay viewer of `replay_view.py` was the prototype of the standalone mod in `../replay_mod/`; prefer the
mod, which needs neither Python nor balatrobot.

## Known differences between the shipped game and vanilla 1.0.1o

The shipped game here is Steamodded plus a bridge mod, not the vanilla code. One difference mattered for fidelity:
under Steamodded 1.0.0-beta-1814a, `Blind:modify_hand` assigns The Flint's halved chips and mult to the globals only,
so the halving is lost as soon as a card or joker adds anything. `mod_patches/flint_shim.lua` restores vanilla
behaviour; `flint_probe.py` runs a short game to confirm it. `ORACLE_SHIPPED_FLINT=1` makes the headless oracle
reproduce the unshimmed game, which is how lockstep differences were attributed to it.

## Certification

`CERT_REPORT.md` has the numbers of the first campaign (10 full runs, 727 actions, every state field compared after
every action, no mismatch) and the v2 flows (booster packs, skips, sells, wins). Later lockstep checks of long Gold
runs against the headless oracle (`oracle_lockstep.py`) are how the remaining engine-versus-game differences were found
and fixed; they are tracked in the engine's own parity fixtures (`engine/tests/fixtures/`).
