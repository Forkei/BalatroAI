# engine-py — RL environment bindings over balatro-engine

PyO3 (abi3) module `balatro_env` implementing `docs/ENV_SPEC.md`:
factored actions with natively exported masks, entity-token observations
with integer catalog IDs, win/loss termination, seed-exact reproducibility,
`clone_state`/`restore_state` for MCTS, and a sequential+rayon vectorized
twin.

## Layout

```
engine-py/
  src/spec.rs        static shapes / feature columns / action numbering
  src/catalog.rs     content.rs-order catalog IDs (id 0 = padding)
  src/core.rs        pure-Rust env core (obs, masks, validation, reward)
  src/lib.rs         PyO3 surface (BalatroEnv, BalatroVecEnv, tables)
  src/vecenv.rs      pure-Rust vec env: slots, auto-reset, curricula, lean array step
  src/packed.rs      packed batch layout (obs_f/obs_i/mask_b/mask_i), exported in env_spec()["PACKED"]
  src/subsets.rs     the 637 play/discard subsets of the 10-slot hand window (== policy.SUBSETS, engine preview::SUBSETS)
  src/obs_v4.rs      observation v4 fields (sub_play, g_pv, shop_x, pack_x, jokers_x, g_x)
  src/whatif.rs      what-if lanes: snapshot / restore / fair worlds / hold (tests/whatif.rs)
  src/obs_r5.rs      env revision 5 information columns (g_r5, tok_r5); reach and capacity rows live in `x5` (spec.rs `X5_*`, core.rs `fill_obs`)
  tests/reach_env.rs, tests/capacity_env.rs, tests/reach_parity.rs  env revision 5, reach and capacity (README section of that name)
  examples/capacity_study.rs  self-play capacity study (how large do hands, joker rows, consumables get)
  python/bench_r5.py  CPU cost of revision 5 (env step, packed row, policy forward)
  python/packed.py   packed buffers (numpy/torch) -> the policy's obs/mask dicts (views)
  python/shop_oracle.py  shop-headroom oracle (docs/SHOP_ORACLE.md)
  python/bench_env.py  env-only throughput, dict API vs array API on a recorded trace
  python/tests/      array-API equivalence gate, buffer/subset tests (pytest)
  tests/golden_digest.rs  684-episode digest of obs/masks/rewards (v3 fixture must NEVER change; v4 fixture separate)
  tests/obs_v4.rs    obs v4 fidelity / determinize-invariance / leak / behaviour tests
  tests/env_tests.rs rust unit tests (obs/masks vs hand-built Game states)
  examples/bench.rs  pure-Rust throughput probe
  python/smoke.py    random-legal-action smoke: invariants + throughput
  python/balatro_gym.py  Gymnasium wrapper, STATIC flat Discrete(1320) (first 482 = the original layout, window rows appended)
```

## Build (Windows, local dev)

```powershell
cd engine-py
uv venv .venv
uv pip install --python .venv maturin numpy gymnasium
# maturin needs to target the venv; if a conda base env is active,
# unset CONDA_PREFIX for this call (maturin refuses ambiguity):
$env:VIRTUAL_ENV = "$PWD\.venv"; Remove-Item Env:CONDA_PREFIX -ErrorAction SilentlyContinue
.venv\Scripts\maturin.exe develop --release
```

Build notes: `mimalloc` (default cargo feature, ~1.2-1.5x faster engine steps)
compiles C with cc-rs. A conda-activated shell exports MinGW `CC`/`AR`/`CXX`, which
cc-rs would otherwise apply to the MSVC target (archiver step fails);
`engine-py/.cargo/config.toml` neutralises that with empty, target-specific
`CC/CXX/AR_x86_64_pc_windows_msvc` overrides (cc-rs then auto-detects cl.exe /
lib.exe), so `cargo build|test` and `maturin develop` work in such a shell without
unsetting anything. This only applies when cargo runs from `engine-py/` (cargo
reads `.cargo/config.toml` relative to the cwd); `python/tests/test_build_env.py`
guards it. `--no-default-features` drops mimalloc entirely.
`[profile.release]` is fat-LTO / 1 codegen unit; `target-cpu=native` was measured
and gave no gain (and breaks portability), so it is not set.

Test / verify:

```powershell
cargo test --release                      # the rust unit and integration tests (golden digests, parity replays)
.venv\Scripts\python.exe python\smoke.py  # 100 random episodes + invariants
.venv\Scripts\python.exe python\balatro_gym.py  # flat-wrapper self-check
cargo run --release --example bench       # pure-Rust throughput
```

## Python API

```python
import balatro_env as be

env = be.BalatroEnv({"endless": False, "max_steps": 10_000})
obs, mask, info = env.reset(seed=42)          # int|str|None; info["seed"] = resolved
obs, reward, terminated, truncated, mask, info = env.step(action)
actions = env.legal_actions()                 # concrete (type, args) dicts
snap = env.clone_state(); env.restore_state(snap)   # MCTS support

vec = be.BalatroVecEnv(8, config)
obs, mask, infos = vec.reset()                # batched numpy, auto-seeds
obs, rew, term, trunc, mask, infos = vec.step(list_of_action_dicts)  # auto-reset

be.catalog_keys() / be.catalog_names() / be.catalog_id(key)  # id <-> key tables
be.blind_keys() / be.tag_keys()
be.unlockable_keys()                          # 45 locked-joker keys (unlock-mask order)
be.env_spec()                                 # all static shape constants
```

Action dicts: `{"type": int}` plus, per type: `cards` (hand indices, play=2 /
discard=3), `index` (entity slot), `to` (move_joker=7), `targets` (hand
indices in click order, use_consumable=6 / pick_pack_card=12). The click order
matters for exactly one card, The Death: the real game copies the RIGHTMOST selected
card onto the other. With `ordered_targets: true` the env makes the LAST target the
copied card (it drags it to the right first, like a human); without the key the engine
copies the card at the higher hand slot whatever the order. Type 17 `reroll_boss`
(env revision 5) takes no arguments. Buy row 6 is the voucher. Illegal actions raise `balatro_env.IllegalActionError` — the
exported masks should have prevented them.

Config keys: `endless` (keep playing after the ante-8 win; the run then ends only by dying, see "Large numbers"), `max_steps`, `reward_blind_base`, `reward_boss_extra`,
`reward_win_bonus`, `reward_loss_frac_scale` (reward v1 per ENV_SPEC: blind
cleared -> base*ante/win_ante (+boss extra), loss -> log-fraction of the blind
requirement, terminal win bonus; no synergy shaping), plus the unlock-set
domain-randomization keys `unlock_mode`, `unlock_p_fresh`, `unlock_p_full`
(below), plus `stake` (1..8), `deck` (15 certified Backs), `force_boss`, and the observation keys `obs_version` (3, 4 or 5), `preview`, `mask_unmodeled_skips`, `move_budget` (see "Observation v4" and "Env revision 5").

**`reward_type_play`** (a hand-type push; the development log section 30): a map `{hand type name: bonus}`,
for example `{"flush": 0.05}`. Names are those of the build goals (`env_spec()["BUILD_GOALS"]`: `flush_five`, ...,
`flush`, `straight`, `pair`, `high_card`; case-insensitive, spaces and dashes read as underscores). A bonus is paid
once per PLAY whose SCORED hand type, as the engine scores it after the boss rules, is that type: a Flush through
Four Fingers or Smeared Joker is a Flush, a Straight Flush is NOT a Flush unless `straight_flush` is listed, a play
the boss rejects (The Mouth, The Eye, The Psychic) pays nothing, and discards pay nothing. The bonus is added to
that step's reward in the vector env, the single env and after a snapshot / restore alike (it is part of the env
config, not of the state). Absent, `None` or `{}` = the key is not there: reward, obs and masks are byte-identical.
A non-empty map, even of zeros (`{"flush": 0.0}`), switches on the per-type play counters
(`vec.finished_type_plays()`, `final_plays`) without changing a reward; the counters count a rejected play too.
Refused (ValueError): an unknown name or `none`, a bonus that is not a finite number, a type given twice, a value
that is not a map. `train_v3.py` strips the key from its periodic evaluation (a panel is always the plain game) and
logs a `[types]` line (the share of plays per scored type over the latest 500 episodes, Flush and Pair apart);
`evalkit.py --count-types` prints the same shares for a panel.

### Lean array API (`BalatroVecEnv`, training hot path)

The dict API (`reset`/`step`) is unchanged and still what MCTS scripts use. For
training, `step_arrays` does the whole batch with no per-env Python object:
actions come in as int64 arrays, obs/masks/outputs land in PERSISTENT packed
buffers written inside the parallel region.

```python
vec = be.BalatroVecEnv(N, config, threads=8)   # threads=None -> rayon global pool
bufs = vec.buffers()                           # dict of numpy arrays, mutated in place
#   or bring your own (e.g. pinned torch):  tens, arrs = packed.alloc_buffers(N); vec.bind_buffers(arrs)
vec.reset_arrays(seeds=None)                   # obs/masks -> buffers
n_done = vec.step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt)   # int64 [N],[N],[N],[N,3],[N]
finished = vec.take_finished()                 # [(env, seed_played, seed_reset_to)] for envs that ended
obs, masks = packed.unpack(bufs)               # policy dicts (zero-copy views; see python/packed.py)
```

Buffers (`env_spec()["PACKED"]` has every offset/shape): `obs_f` f32 [N,13417] (v3 part = first 2368, v4 part up to 10212, then env revision 5,
then the 12 `g_build` columns of the build goals), `obs_i` i64 [N,64], `mask_b` u8 [N,831] (the last 637 = `play_sub_mask`,
all ones without a build goal), `mask_i` i32 [N,36]; per-env `reward`
f32, `terminated`/`truncated`/`blind_cleared`/`fallback`/`final_won` u8,
`final_ante`/`final_rung` i32 (`final_*` = ante/won/rung of the game BEFORE the
auto-reset; meaningful where `terminated|truncated`), plus `final_goal` i32 and
`final_goal_reached` u8 (the episode's goal ante and whether its boss fell, see "Goals"), and `final_restart` /
`final_stake` i32 (the ante a wall-start restart began at, 0 = a full game, and the episode's stake;
`docs/WALL_STARTS.md`; `lane_progress()` / `wall_stats()` describe the running lanes and the ring), and the build-goal
outputs `final_build` / `final_build_end` / `final_build_switches` / `final_plays` / `final_build_plays` /
`final_build_plain` i32 and `build_point` u8 (all 0 without the keys; `docs/BUILD_GOALS.md`, with `build_goals()`, `finished_type_plays()`,
`set_build_goals(lanes, goals)`). Action semantics are
exactly `policy.actions_to_dicts` + `train_v2.fill_fallbacks` (`a_type < 0` ->
first legal action, flagged in `fallback`). Bound buffers must be C-contiguous,
writeable, exact dtype/shape and mutually disjoint; do not resize/free them or
touch them from another thread while a step runs (the GIL is released).
`vec.profile(True)` + `vec.profile_stats()` give a per-phase CPU breakdown.
Errors: a reserved/unknown action type or out-of-range index raises before any env
steps; an engine-rejected action raises `IllegalActionError("env <lowest idx>: ...")`
AFTER the pass (the other envs have advanced, as in the dict API). Rejected rows are
not left stale: their obs/mask rows are rewritten from the env's real current state,
their per-env outputs are neutral (reward 0, flags 0, final_* = current) and they
have no `take_finished` entry.
`python/tests/test_array_equivalence.py` proves byte-equality with the dict API.

### What-if lanes (`src/whatif.rs`, docs/SHOP_ORACLE.md)

```python
h = vec.snapshot(lane)                          # copy of the lane's whole env state -> handle
vec.restore(lanes, handles, world_seeds=None)   # lanes become clones (exact), or FAIR worlds of them
vec.set_hold(lanes, True)                       # held lanes never auto-reset (see below)
vec.held_done()                                 # per lane: held and its game ended
vec.free_snapshots(handles); vec.clear_snapshots(); vec.num_snapshots
vec.lane_info(lane)                             # ante, round, state, dollars, blind_states, jokers, ...
```

`restore` rewrites the lanes' obs / mask rows in the bound buffers (neutral per-env
outputs) and clears their finish records. A world seed re-samples everything the
player cannot see as a function of (public information, seed) only: draw order and
face-down identities (canonical order + private shuffle), the whole RNG, the
Idol / Mail-In / Ancient / Castle targets nobody can see, the next boss and tags in
the post-boss window, a voucher not yet shown; the v4 observation is unchanged. A
held lane reports its game's end once (flags, final_*), then ignores actions and
repeats that terminal row (reward 0) until restored or reset; it still consumes its
auto-reset seed-plan entry, so the other lanes' rows and seed streams are exactly
those without holds. Tests: `tests/whatif.rs`, `python/tests/test_whatif.py`.

### Unlock-set domain randomization (`unlock_mode`)

A fresh Balatro profile only has 105 of the 150 jokers unlocked; the other 45
(content.rs `JOKERS` with `unlocked == false`) unlock through play. `unlock_mode`
randomizes which of those 45 a run starts with, so a policy trains across the
whole unlock spectrum instead of only the base pool:

- `"fresh"` (the Rust default; `train_v3.py` and `evalkit.py` default to `random`) — base 105-joker pool, identical to the old behavior
  (empty `unlocked_extra`, `Game::new_run(seed)`).
- `"full"`  — all 150 jokers available (every unlockable injected).
- `"random"` — sample a NEW unlock set every `reset`. Branch distribution
  (config, sane defaults): with `unlock_p_fresh` (0.25) the empty set, with
  `unlock_p_full` (0.25) the full set, otherwise a "middle" subset of the 45
  of size `k ~ Uniform{0..=45}` with `k` jokers chosen uniformly. This hands
  the agent both extremes AND the continuum between. `unlock_p_fresh` and
  `unlock_p_full` must be `>= 0` and sum to `<= 1`.

Injection uses the engine's `Game::new_run_unlocked(seed, unlocked_extra)` — the
keys pass the pool `unlocked ~= false` gate before the start_run item draws,
exactly as the real game applies meta.jkr unlocks at boot. (5 of the 45 are
Legendary/rarity-4 and pass that gate regardless, so injecting them is a no-op;
they stay in the set to keep the observable bitmask aligned to the JOKERS-locked
block.)

**Observable.** A human knows what they have unlocked, so the agent must too
(else it cannot reason about holding out for a not-yet-unlocked joker like
Blueprint). The global vector carries a 45-bit availability bitmask
(`spec::G_UNLOCK_MASK`, `unlockable_keys()` order; 1 = unlocked this episode)
plus a scalar `unlock_fraction` (`G_UNLOCK_FRACTION`). `info["unlock_count"]`
and `info["unlock_keys"]` mirror the injected set.

**Reproducibility.** The env holds zero RNG state (ENV_SPEC #3): the unlock
sampling stream is derived purely from the resolved 8-char game seed
(FNV-1a(seed) -> splitmix64), so `reset(seed)` with a fixed `unlock_mode`
reproduces the exact same unlock set AND game every time — required for the
recorder/replay. Same `(seed, unlock_mode)` -> identical trajectory.

**Other axes.** Decks (all 15 Backs, `deck` / `deck_mix`) and stakes 1-8 (`stake` /
`stake_mix`) are configurable and used by the trainers. The 16 locked tier-2 *vouchers* and the
5 gated skip tags join this sampling at `obs_version` 5 (below, "Env revision 5"); at revisions
3 and 4 they stay at the fresh baseline and are not surfaced.
Locked *consumables* are never gated (they have no `unlocked` field), so they
need no injection.

## Goals (`goal_ante`, `goal_ante_mix`)

By default every episode has one objective: clear the boss of ante 8. A **goal ante G** makes the
objective an input. The net is told G through the two horizon columns of the global vector, so one net
can be asked to "just win" (G = 8) or to "go deep" (G = 10, 12, 16 ...), and can be trained on a mix.
G is an **env-level** notion: the engine's own `Game::win_ante` stays 8 (showdown bosses at multiples of 8,
`Game::won` set after ante 8, shop / item generation), and nothing under `engine/` knows about goals.

Config keys (single env and vec env):

| key | meaning |
|---|---|
| `goal_ante` | integer >= 1; the episode's goal. Absent = the game's own horizon, 8 |
| `goal_ante_mix` | per-episode draw of G: `{"8": 0.6, "10": 0.15, "12": 0.15, "16": 0.1}` (int or string keys) or `[[8, 0.6], [10, 0.15], ...]`; weights >= 0, not all zero. Wins over `goal_ante`. `{}` / `[]` / `None` = off |

The mix draws like `stake_mix`: a pure function of the episode seed (FNV-1a(seed) ^ salt through one
splitmix64 step, salt `MIX_SALT_GOAL`, distinct from the stake and deck salts, so the three draws are
independent). It is deterministic for a seed and a config, independent of thread count and env order, and
it consumes no game RNG stream. `be.mix_goal(seed, mix)` returns the goal an episode with that seed gets.

Semantics with goal G (`endless: false`):

* **Termination.** The episode ends with the win bonus (`reward_win_bonus`) when the boss of ante G falls
  (the ante becomes G + 1). G < 8 ends early at ante G. G > 8 runs on past the engine's ante-8 win exactly as
  the real game's endless mode does; the ante-8 win then pays nothing special (`final_won` is still the
  engine's win, see below).
* **Progress reward** scales with `ante / G` instead of `ante / 8`: `reward_blind_base * ante / G` per blind,
  `reward_boss_extra * ante / G` more per boss. The loss term and the optional shaping terms (`score_coef`,
  `money_coef`, `deck_quality_coef`, `step_penalty`) are unchanged.
* **Observation.** `G_ANTE = ante / G` (was `ante / 8`), `G_WIN_ANTE = G / 8` (was 1.0). No other column
  reads the horizon: the other ante features (`G_ANTE_LOG`, the requirement previews, `PV_L_ANTE_LEFT`) are
  about the game's own antes and blinds, and are bit-identical whatever G is.
* **`endless: true`** keeps what it did before: nothing terminates at the goal. The win bonus is still paid
  once per episode, at the first time the ante crosses the goal (not at ante 8 when G differs), and
  `goal_reached` is set. Later crossings pay nothing: Hieroglyph / Petroglyph lower the ante by one, so an
  endless run can cross the goal again.
* **Antes >= 39.** The blind requirement is NaN from ante 39 (section "Large numbers"), so a goal above 38 can
  never be reached; the run dies at ante 39.
* A **start rung** (`set_rung_curriculum`, kind `start`) sets the engine's `win_ante` as its horizon. With no
  goal key the goal follows it, as before; with a goal key the goal wins. A rung that starts above an explicit goal could
  never reach it (the ante is already past it), so `set_rung_curriculum` raises `ValueError` when the config's
  goal (the lowest ante of a mix) is below a rung's start ante (start rungs 8 by default, shop rungs 9, hand
  rungs only when `ante` is given), except a goal equal to the engine's win ante under that rung (8, or the
  start rung's own `win_ante`), which fires through `Game::won` from any start ante.

Outputs. The single env's `info` carries `goal_ante` and `goal_reached` (the boss of the goal ante has fallen
this episode). The vec env's dict API adds `final_goal` and `final_goal_reached` to the info of a finished env;
the array API adds two per-env buffers, `final_goal` (int32) and `final_goal_reached` (uint8), next to
`final_ante` / `final_won`, with the same meaning (values of the episode that just ended, read before the
auto-reset). `final_won` keeps meaning "the engine's own win (ante 8 cleared)": for any G other than 8 use
`final_goal_reached` to ask "did it do what it was asked". At G = 8 the two are equal.

**Identity.** With no goal key (G = 8) everything is bit-identical to the env before goals existed: the
golden digests (`tests/golden_digest.rs`, three fixtures) pass unchanged, and `{"goal_ante": 8}` equals no key
step for step.

**Evaluating at another goal.** `evalkit.py --env-json '{"obs_version": 4, "auto_order": true, "goal_ante": 12}'`
(a `--env-json` replaces the default `{"obs_version": 4}`, so repeat it). `won` in the rows then means "goal
reached", each row gets a `goal` column (only when a goal other than 8 is possible, i.e. a mix or `goal_ante` != 8: CSVs of plain and of `{"goal_ante": 8}` runs keep the old columns), and the
summary adds the share of runs that reached ante 9, 10, 12 and 16 or deeper when the goal is above 8. The
periodic eval of `train_v3.py` strips `goal_ante_mix` (like `stake_mix` and `deck_mix`) and so runs at the plain
goal; its `[goals]` log line (same cadence as `[stakes]`) gives, per G, the share of recent episodes, the rate
at which the goal boss fell and the mean final ante.

**Step cap.** `max_steps` (default 10000) counts agent decisions. The v4b net's wins at G = 8 take 214-250
steps on average and at most 362 (benchmarks/baselines/v4b/*.csv), about 25-45 steps per ante, so a 16-ante run
needs of the order of 500-800 steps and the default has more than 10x headroom. `evalkit.run_panel` has its own
`step_cap` (default 4000, counted and reported as truncations, never as losses): 6x headroom at 16 antes.
The same net played at G = 12 (zero-shot, 200 seeds, runs that reach ante 10-11) averaged 273 steps with a maximum of 427. `tests/goal.rs` walks a G = 16 run with the cheapest possible play in 190 steps.

Tests: `tests/goal.rs` (19 tests), `python/tests/test_goal.py`.

## The hand window (10 slots) — what the policy can play and discard (consumable and pack targets address every hand token, see "Env revision 5: reach and capacity")

The play / discard head addresses hand slots `0..HAND_WINDOW` (`HAND_WINDOW = 10`,
`env_spec()["HAND_WINDOW"]`, engine constant `preview::SUBSET_SLOTS`; the ONE
number to change to resize it). Before 2026-11 it was 8: with 9+ cards (Paint
Brush, Palette, Juggler, Turtle Bean, Troubadour, Juggle Tag, Painted Deck) the
lowest cards could neither be played nor discarded (the hand is sorted high rank
first), which cost the v4a net 21 points of win rate for +1 hand size and let a
Cerulean Bell forced card sit where no action could name it.

* **Subset table, nested.** `SUBSETS` = the original 218 rows over slots 0..7 first
  and unchanged (a hand of <= 8 cards sees exactly the table it always saw), then
  the 163 rows that contain slot 8, then the 256 that contain slot 9 (637 rows).
  Within an added block: size ascending, lexicographic. `rows_for_slots(w)` /
  `rows_for_hand(n)` give the prefix a hand can reach. `sub_play` has 637 rows,
  `a_sub` is `0..636`; rows a small hand cannot reach are zero / masked.
* **Hands of <= 8 cards: nothing changed.** Every observation and mask value is
  bit-identical to the pre-window build, and old checkpoints load (no new
  parameters) and compute the same actions and log-probs
  (`python/tests/test_handwindow_equiv.py`: 82k recorded env states digest for
  digest, 716 net states; the golden digest `golden_digest_v4_legacy_view`:
  596 of 596 small-hand episodes identical). The one deliberate exception is the
  face-down rule below.
* **Hands of 11-16 cards (revisions 3 and 4).** The cards beyond the window stay visible as
  hand tokens (up to `MAX_HAND = 16`) but cannot be played, discarded or counted in the
  subset head (they CAN be the target of a consumable or pack card: the target head reads
  all 16 tokens). Revision 5 removes the limit with the `reach` action (see "Env revision 5:
  reach and capacity").
* **Cerulean Bell.** The Bell forces one random hand card into every play and
  discard (blind.lua:572-587; cardarea.lua:188-205: it stays highlighted and cannot
  be unselected), uniformly over ALL hand cards. When that card sits at real index
  `f >= 10` the env swaps it with window slot 9: `core::HandPerm` (a permutation of the hand
  slots; the Bell swap is an involution, revision 5 adds the reach swaps on top, identity
  otherwise). Hand token 9, `card_mask`, `card_forced_mask`, the
  `sub_play` rows, `a_sub`, and the hand targets of consumables ALL speak WINDOW
  slots; the env translates back to real positions when it executes an action
  (`vecenv::decode_row`, dict path, tactician and `legal_actions()` always use real
  positions). So the forced card is always addressable and every legal row names
  slot 9.
* **Dict actions.** `policy.actions_to_dicts` emits `"slots": "window"` on every
  action that carries hand indices (`cards`, `targets`); `BalatroEnv.step` /
  `BalatroVecEnv.step` translate those. A dict without the key (e.g. an entry of
  `legal_actions()`) is in real positions. `vecenv::encode_row` is the inverse
  (real action -> array row) for tests and tools. Anything that hands a policy
  dict to something other than `env.step` (the real-game bridge
  `harness/watch_play.py`, recorded games) must first call
  `BalatroEnv.to_real_action(d)`; `BalatroEnv.to_window_action(d)` goes the other
  way (what `mcts/gx_corpus.py` uses to build `a_sub`). Both are the identity
  unless a Cerulean Bell card sits at real index >= 10. A real card pushed out of
  the window by that swap (the one at real index 9) cannot be addressed.
* **Preview rows** (`sub_play`) are previews of the REAL cards behind each window
  row (so with the Bell permutation active row `r` previews the cards
  `perm(r)`), exact against `Game::play` for 9- and 10-card hands
  (`engine/tests/preview_parity.rs`: 133k window-row plays checked, 24k of them
  under flip / debuff bosses).
* **Face-down cards (D4).** A held face-down card no longer blanks the whole
  preview. A play that CONTAINS a face-down card still has no preview; a play that
  leaves one in hand is previewed unless the hidden card could change the score:
  a non-debuffed joker that reads held cards (Mime, Shoot the Moon, Baron,
  Reserved Parking, Raised Fist, Blackboard), or a Steel card anywhere in the
  deck. That condition is a function of public information (`preview::held_sensitive`),
  so the withholding itself reveals nothing. Config `precise_facedown: false`
  restores the strict pre-window rule (any held face-down card blanks every row)
  for bit-exact reproduction of old observations. Leak tests: observations are
  bit-identical under `determinize` (all hidden identities and the draw order
  resampled) on 10k random states and on 400 flip-boss states with 9-13 card hands
  (`tests/handwindow.rs`), and the preview is withheld in 211 of 211 states where a
  hidden card could matter.
* **Cost.** `sub_play` grows from 218 to 637 rows: the packed float row is
  10,212 floats (was 5,184); a rollout of N=512 x T=128 stores 2.49 GiB of
  observations (was 1.27 GiB). The subset head computes the original 218 rows for
  every sample and the 419 extension rows only for a gather of `N // 8` samples
  holding more than 8 cards (`BalatroPolicy.ext_rows`, `policy.pick_ext`;
  `PackedActor`, `GraphActor`, `PPOUpdater`, `evalkit`, `shop_oracle` do this, a
  bare `policy.act` is dense). A batch with more such samples than the gather
  holds (Painted Deck / Paint Brush: 25-35%) replays a dense-head CUDA graph
  captured lazily per K bucket (the updater first groups the >8-card rows into
  their own chunks); evalkit / shop_oracle run it eagerly. Measured with the v4a
  net: on a Red-like mix `train_v3` smoke -2.8% steps/s, update unchanged, +about
  1.4 GB VRAM at N=512 x T=128; on a 100% Painted mix the env step is 2.7x
  (the exact preview of up to 637 rows per state), acting +40%, the update +72%
  with +1.1 GB reserved (the development log 12.7 and 12.8).

## Mask dict

`action_type_mask (19)` (16 reserved and always false; 17 = reroll_boss and 18 = reach, true only at obs_version 5), `card_mask (16)`, `card_forced_mask` (Cerulean Bell
forced inclusion; both indexed by window slot, see above), `joker_mask` (sell targets), `joker_move_mask`,
`consumable_sell_mask`, `consumable_use_mask`, `shop_mask` (buy rows; 6 = voucher,
rows 4 and 5 can hold Voucher-Tag vouchers), `shop_buy_and_use_mask`, `pack_open_mask (2)`, `pack_mask (5)`,
`mask_x5 (90)` and `use_target_bounds_x5 (12,2)` (the entries past the 16 / 10 / 4 / 2 rows above, revision 5, all false / (-1,-1) below it),
`select_bounds (2,2)` = [[play_min,play_max],[discard_min,discard_max]]
(below obs_version 5 The Psychic raises play_min to 5 when satisfiable; revision 5 does not), `use_target_bounds
(4,2)` per consumable slot ((0,0) = untargeted, (-1,-1) = unusable).
Target bounds are necessary-but-not-sufficient for content-dependent cards
(Aura needs an edition-free target); `legal_actions()` enumerates exactly
valid target sets.

## Observation dict (all fixed shapes; ids are int64, features float32)

`hand (16,26)`, `jokers_id (10)`, `jokers (10,16)`, `consumables_id (4)`,
`consumables (4,9)`, `shop_id (9)`, `shop (9,14)`, `pack_id (5)`,
`pack (5,26)`, `pack_effect (5,6)`, `deck_remaining (52)` draw-pile counts, `deck_aux (19)`
(zone sizes + enhancement/seal/edition counts), `deck_mods (40,26)`, `global (359)`,
`global_ids (4)` (boss / current blind / next voucher / open pack). These are the shapes of revisions 3 and 4;
revision 5 adds `x5 (952)` and `x5_id (32)` with the rows past these capacities (hand 16.., jokers 10..,
consumables 4.., Voucher-Tag vouchers 2..), see "Env revision 5: reach and capacity".
Face-down cards keep their position with identity features zeroed and the
face_down flag set. Feature-column meanings are documented in
`src/spec.rs`; unbounded scalars are sign(x)*log2(1+|x|)-scaled.

The tail of `global` (`spec::G_UNLOCK_MASK`, index 285) is the 45-bit
unlock-availability bitmask + `unlock_fraction` scalar described under
`unlock_mode` above (this is what grew `global` from 285 to 331).

**Deck-elimination fairness fold.** `deck_remaining` (and the enhancement /
seal / edition counts in `deck_aux[3..19]`) fold in the FACE-DOWN cards
currently in hand. Rationale: the agent knows its full deck composition, its
visible hand and its discard, so by conservation it could otherwise EXACTLY
deduce the identities dealt face-down — defeating the face-down bosses (The
Fish / House / Mark / Wheel), which a human cannot do (the game hides which
cards left the deck into face-down slots). Pooling each face-down card back
into the draw distribution makes a face-down slot indistinguishable from a
still-in-deck card: the agent knows "N slots are face-down, each drawn from
this pooled distribution", matching human uncertainty. The `face_down` flag and
the slot's sorted rank-position stay visible; only the exact identity becomes
non-deducible. Zone sizes (`deck_aux[0..3]` = draw-pile / hand / discard counts)
stay exact — the agent already sees how many slots are face-down, so keeping
them leaks nothing. (The shipped game's deck-view semantics should be confirmed
against the harness; the human-matching fold is implemented regardless.)

## Observation v4 (`obs_version: 4`)

Implemented subset "v4.0" of `docs/V4_DESIGN.md` section 3 (phases A and B). Select with
the env config key `"obs_version"`: `3` (default) is the legacy env, **bit-identical** to
before (the committed golden digest `tests/fixtures/golden_digest.tsv` is unchanged); `4`
turns on the new fields and the behaviour changes below.

Every v4 field is a pure function of what the player can see or compute, **never reads or
advances an RNG stream** (the preview is the engine's stateless `PreviewMode::LuckFree`),
and is **zero (not stale) when not applicable**. With `obs_version 3` all the new fields
exist but are all zero. New fields are appended after `global` in `obs_f` (the first
`OBS_F_V3 = 2368` columns are the v3 layout, untouched); `env_spec()["PACKED"]` is the
single source of truth and `python/packed.py` exposes them automatically under the keys
below (the dict API returns the same keys, byte for byte — see
`python/tests/test_array_equivalence.py`). The existing policy ignores the keys it does
not know. Row size grew from 2368 to 5184 floats (20.7 KB/env): slice `[:, :OBS_F_V3]` if
you only ship the v3 part to the GPU.

### Config keys

| key | default v3 / v4 | meaning |
|---|---|---|
| `obs_version` | `3` | `3`, `4` or `5` (anything else raises `ValueError`); 5 = env revision 5, see "Env revision 5" |
| `precise_facedown` | `true` | v4 only: `true` = a held face-down card withholds the preview only when it could change the score (see "The hand window"); `false` = the strict pre-window rule (any held face-down card blanks every row), bit-exact with the old observation |
| `preview` | `true` | v4 only: compute `sub_play` and the preview columns of `g_pv`. `false` = no-preview control arm on the same stack (`g_pv` pace/blind columns 3,4,7..16 stay) |
| `mask_unmodeled_skips` | `false` / `true` | mask `skip_blind` when the offered tag's effect is not modeled by the engine. All 24 tags are modeled since the tag pass, so this never masks anything today; kept as the guard for future content. Applies in either version if given explicitly |
| `move_budget` | `-1` / `3` | max CONSECUTIVE `move_joker` actions before `move_joker` is masked (`action_type_mask[7]` and `joker_move_mask`) until any other action; `0` = always illegal; negative = unlimited. Counter resets on any other action and on reset; it is part of `clone_state`/`restore_state` and of the golden digest state |
| `stake_mix` | unset | 8 relative weights for stakes 1..8: each episode's stake is drawn from them as a pure function of its seed (a replayed seed is the same game); overrides `stake`. `balatro_env.mix_stake(seed, weights)` returns the same draw for bookkeeping |
| `deck_mix` | unset | `{deck name: weight}` (names as for `deck`): each episode's deck is drawn the same way; overrides `deck`. `balatro_env.mix_deck(seed, weights15)` returns the index into the 15 Backs |
| `goal_ante` / `goal_ante_mix` | unset (goal 8) | the episode's goal ante G (the boss of ante G ends the episode with the win bonus; progress reward and the two horizon columns scale with G) and its per-episode draw, see "Goals" |
| `challenge` / `challenge_mix` | unset | the game's 20 challenges (the development log 29.26). `challenge`: one id (`"c_omelette_1"`, `"omelette_1"`), name or index 0..19 (`be.env_spec()["CHALLENGE_IDS"]`) for every episode. `challenge_mix`: `{id or index: weight, "plain": weight}` or a list of 20 / 21 weights, drawn per episode from the seed (`be.episode_challenge(seed, cfg)` gives the label), so a replayed seed replays its challenge. A challenge episode is what the challenge menu starts: stake 1, the Challenge Deck, the challenge's own kit, restrictions and rules; it ignores `stake`, `stake_mix`, `deck`, `deck_mix` and `start_kit`, and never enters rungs, wall starts or build goals. Reported in `info["challenge"]` / `["challenge_index"]` and the per-env output `final_challenge` (-1 = plain). `deck` / `deck_mix` still refuse the Challenge Deck. No new observation array: see log 29.26 for the rules the net cannot see. Unset = bit-identical to a build without the keys |
| `start_kit` | unset | the run starts holding jokers / consumables / vouchers / money, as the real game's Challenge-mode start does (see "Start kits" below). Explicit `{"jokers": [...], "vouchers": [...], "consumables": [...], "dollars": n}` or a per-episode sampler `{"prob": .., "n_jokers": [..], ...}`. Observation and mask shapes never change; without the key everything is bit-identical |
| `auto_order` | `false` | the ENGINE orders the jokers (`balatro_engine::joker_order`): hand-independent macro order after every joker-set change and blind selection, plus a per-hand re-order while a Blueprint/Brainstorm is owned. `move_joker` is then masked, except with a budget of 2 while a Ceremonial Dagger is owned. Any obs version. Measured on run6c (SOLVE-1000): 0.771 vs 0.775 with the net's own ordering (paired -0.004 +/- 0.021); with no ordering at all the same net drops to 0.617 |
| `auto_card_order` | `v >= 5` | the ENGINE arranges the hand cards of every play (`balatro_engine::card_order`): just before a play it seats the arrangement of the played cards (scoring order: Hanging Chad, Photograph, per-card xMult against +mult) and of the held cards (Steel / Baron / Shoot the Moon / Raised Fist, Mime) that is best by the exact luck-free preview (clears the blind, then score, then dollars, then the unarranged order), and the `sub_play` rows are each subset's preview under ITS best arrangement, so what the net sees is what happens. A human does this by dragging cards, for free; the arrangement is gone at the next draw. Exact against brute force over every order on 12,000+ random boards (`tests/card_order*.rs`; exact for hands of up to `card_order::SEARCH_MAX_HAND` = 32 cards, and with a Raised Fist tie for up to `HELD_ENUM_MAX` = 8 free held cards, beyond which the arrangement is a valid but not necessarily best one, still scored exactly by the preview; a hand of more than 32 cards is played in the order it has); cost: +10 us per hand-state observation, 0.93x steps/s on whole episodes (`examples/bench_card_order.rs`). Default: ON at `obs_version` 5, off at 3 and 4 (the fixed rank-descending order, bit for bit: golden digests). Any obs version (the rows exist from v4) |
| `ordered_targets` | `v >= 5` | The Death honours the click order of its two targets: the LAST target is copied onto the first (the env drags it to the right first). Also for a Death picked from an Arcana pack. Off = the engine's old rule (the card at the higher hand slot is always the source, so a lower card can only be copied upward). No other consumable is order dependent (Lua study in the development log section 23). Default: ON at `obs_version` 5, off at 3 and 4. Any obs version |
| `tactician` | `"none"` | in-round tactician (`balatro_engine::tactics`, docs/TACTICS.md): `"none"`, `"maxplay"` (best previewed play), `"lookahead"` (one redraw, no rollouts), `"rollout"` (K determinized worlds + base-policy rollouts), `"heuristic"` (diagnostic: the base policy alone). When set, the env REPLACES the policy's play / discard by the solver's choice inside `step` (dict and array API); other action types are never touched. The solver reads only public information (canonical determinization, private RNG); its seed derives from the episode seed and a per-env call counter, so runs are reproducible. No change to observations or masks |
| `tactician_k` | `16` | determinized worlds per decision (`1..=4096`) |
| `tactician_scope` | `"plays"` | `"plays"`: override only the SUBSET when the policy chose to play (discards stay the policy's); `"hand"`: override play-or-discard AND subset whenever the policy submits a play or a discard |
| `tactician_max_ante` | `0` | the tactician only acts while the ante is `<=` this (0 = every ante); the net plays the later antes alone |
| `tactician_shadow` | `false` | shadow mode: compute the solver's decision (scope hand) for every play / discard the policy submits, record agreement statistics, apply the policy's own action. Statistics: `BalatroVecEnv.tactics_stats(clear=True)` / `BalatroEnv.tactics_stats()` return a flat `[hands_left 0..5][discards_left 0..5][16]` counter array (layout `core::TS_*`) |

### Fields (float32 unless noted)

**`sub_play` `[637, 12]`** — one row per candidate play subset of the hand window, same order
as the action head (`subsets_table()` / `policy.SUBSETS`, the original 218 rows first), from
`Game::preview_subsets` (LuckFree). Zero row when the subset is not a valid selection or the
state is not SelectingHand (a hand of <= 8 cards: rows 218.. are zero). **Face-down rule:** a
row is all zeros (`pv_ok = 0`) if the subset plays a face-down card, or leaves a face-down card
in hand while that hidden card could change the score (held-card joker / Steel in the deck;
see "The hand window"); with `precise_facedown: false` ANY held face-down card blanks every
row (the pre-window rule). The legal-action mask still allows the play.

| col | name | meaning |
|---|---|---|
| 0 | `pv_ok` | preview shown |
| 1 | `hand_type` | `HandType::index()` 0..11 (HAND_TYPES order), exact integer |
| 2 | `l_score` | `log2(1+score)/16` (`score = floor(chips*mult)`, 0 when rejected) |
| 3 | `l_chips` | `log2(1+chips)/16` |
| 4 | `l_mult` | `log2(1+mult)/16` |
| 5 | `dollars` | `sign(d)*log2(1+|d|)/4`, d = the play's own dollar gain minus The Tooth's cost |
| 6 | `n_scoring/5` | popcount(scoring_mask) (scoring cards + Stones) |
| 7 | `n_played/5` | cards played |
| 8 | `clears_blind` | round chips + score >= blind chips |
| 9 | `rejected` | boss rejects the play (Eye repeat, Mouth mismatch, Psychic < 5 cards) |
| 10 | `luck_dependent` | a luck draw was requested (real score may differ from the luck-free number) |
| 11 | `ox_zeroes_dollars` | The Ox fired |

**`g_pv` `[24]`** — global preview / pace block.

| col | meaning |
|---|---|
| 0 | `pv_valid`: SelectingHand and >= 1 row with `pv_ok` |
| 1 | best `l_score` over `pv_ok` rows |
| 2 | `hand_type` index of the best row (first max) |
| 3 | `log2(1+remaining)/16`, remaining = max(0, blind_chips - chips) (SelectingHand) |
| 4 | `log2(1 + remaining/max(1,hands_left))/16` (pace) |
| 5 | rows with `clears_blind` / 218, capped at 1 (the divisor stays the ORIGINAL 218 so hands of <= 8 cards are unchanged) |
| 6 | any `luck_dependent` among `pv_ok` rows |
| 7, 8, 9 | `log2(1+chips)/16` of the Small / Big / Boss requirement of the current ante (`Game::blind_requirements`; the boss entry is the generic x2 until the boss has been shown) |
| 10 | `boss_known` (`blind_requirements().boss_known`) |
| 11 | `log2(1+x)/16`, x = chips still needed for the rest of this ante (sum over blinds not Defeated/Skipped/Hide, the current one counted at its live requirement minus the round score) |
| 12 | blinds left this ante / 3 |
| 13, 14 | hands_left / 4, discards_left / 4 (SelectingHand only; zero elsewhere) |
| 15, 16 | hands played / discards used this round, / 4 (SelectingHand only) |
| 17 | consecutive `move_joker` actions / 4 (the move-budget counter; always emitted) |
| 18 | `PV_OVERFLOW`: some score-like value (round chips, a blind requirement, a previewed chips / mult / score) is NaN or above 1e300, i.e. the log columns saturated |
| 19 | `PV_REQ_NAN`: a blind requirement of this ante is NaN (ante >= 39, see "Large numbers") |
| 20 | `PV_NAN_SCORE`: some previewed play scores NaN (inf * 0); playing it poisons the round |
| 21..23 | reserved zeros |

With `preview: false`, columns 0,1,2,5,6 and all of `sub_play` are zero.

**`shop_x` `[9, 4]`, `pack_x` `[5, 4]`** — for shop rows / open-pack rows holding a JOKER:
col 0 eternal, 1 perishable, 2 rental, 3 reserved 0 (stake stickers rolled at generation).

**`jokers_x` `[10, 8]`** — hidden per-joker state a human reads off the card (inert placeholder
jokers get zeros):

| col | meaning |
|---|---|
| 0 | Loyalty Card: `loyalty_remaining` as the card shows it / 6. Between hands the displayed value is `(5 - hands_played_since_creation) mod 6` (card.lua:332 creates it at 5; card.lua:3633 recomputes it on every scoring hand). It reads 0 ("Active!") exactly before the hand on which the engine's X4 fires (tested against the engine's own scoring: X4 on the 6th and 12th hand) |
| 1, 2 | Invisible Joker: `invis_rounds/2` (unclamped), ready flag (`invis_rounds >= 2`, duplicates on sell) |
| 3 | To Do List: `(target HandType::index()+1)/12`, 0 = none (the engine models the hand) |
| 4 | Blueprint / Brainstorm: 1 iff the joker they currently copy (right neighbour / leftmost) exists, is another card and its center is `blueprint_compat` (card.lua:4225-4238) |
| 5 | tally shown on the card / 16: Driver's License (enhanced cards), Steel Joker (steel), Stone Joker (stone), Cloud 9 (nines), counted over the whole deck |
| 6, 7 | reserved zeros |

State audit (engine `Joker` fields vs the v3 obs): everything scalar that scales
(`mult/t_mult/t_chips/x_mult/chips/extra`, Yorick's discards in `chips`, Egg's value, Castle's
chips, Ride the Bus, Constellation, Hit the Road...) was already in `jokers[J_MULT..J_EXTRA]`.
Not in v3: `hands_played_at_create` (Loyalty), `invis_rounds`, `to_do_hand`, the copy target's
compat flag, the card tallies and the rolled targets of Idol / Mail-In / Ancient / Castle
(now in `jokers_x` / `g_x`). `ability.type` of the type-jokers is static (identity). Not exposed
(deliberately): Perishable's remaining rounds is already `J_PERISH_TALLY`.

**`g_x` `[40]`** — game-level extras.

| col | meaning |
|---|---|
| 0..7 | stake one-hot (White..Gold) |
| 8, 9, 10 | eternal / perishable / rental stickers enabled (Black / Orange / Gold) |
| 11 | small blind pays no money (stake >= 2) |
| 12 | one fewer discard (stake >= 5) (cumulative stake ladder, game.lua:2049-2059) |
| 13, 14 | The Idol's card: `(rank_id-1)/13` (Ace = 1.0), `(suit_index+1)/4` (suits S,H,C,D) |
| 15 | Mail-In Rebate rank, same encoding |
| 16 | Ancient Joker suit `(suit_index+1)/4` |
| 17 | Castle suit |

13..17 are non-zero only while the corresponding joker is owned or offered in the open
shop / pack (the real game prints the target on that card); an empty deck falls back to the
Lua default Ace of Spades.

| col | meaning |
|---|---|
| 18 | projected end-of-round payout `log2(1+$)/8` (below) |
| 19 | dollars to the next interest bracket / 5 (`(5 - d mod 5)/5` for d < cap; 0 at/above the cap or with no interest) |
| 20 | dollars above the interest cap / 25, clamped to 1 |
| 21 | rental upkeep due per round / 10 (3 per rental joker) |
| 22..39 | reserved zeros |

*Projected payout.* The engine has no non-mutating round-eval path (`end_round` mutates and is
private), so col 18 replays its money lines from public state: blind reward (only paid if
beaten; Small pays 0 from Red stake), `money_per_hand` per hand left (one hand is consumed by
the clearing play in SelectingHand), `money_per_discard`, per-joker round-end dollars
(`calculate_dollar_bonus`, evaluated after the end-of-round pass: Rocket's +$2 upgrade after a
boss, perishable tallies ticking, boss debuffs cleared), Investment tags after a boss, and
interest on the dollars left after rental upkeep and held (face-up) Gold cards. In SelectingHand
every face-up Gold card in the hand counts as held (a Gold card the clearing play uses is not
paid, so the projection is an upper bound there). Random round-end events (Gros Michel /
Cavendish destruction, Riff-Raff and other blind-select spawns) are not modeled. SelectingHand: the blind in play, if cleared
by the next play; BlindSelect / Shop / PackOpen: the blind on deck with a fresh round;
RoundEval: the exact pending `round_eval_dollars`. Tested equal to the engine's
`round_eval_dollars` on 599 SelectingHand states where the clearing play itself moves no money,
and on SelectingHand states with injected held Gold / Red-seal Gold, and on Shop (877),
BlindSelect (346) and PackOpen (180) states walked to the next round and cleared
(`projected_payout_matches_engine_in_shop_blindselect_and_with_held_gold`); a Rocket-on-boss
regression test pins the end-of-round-pass ordering.

### Behaviour changes (all off with `obs_version 3`)

1. **Leak closure** (findings from `vendor/balatro_src/functions/UI_definitions.lua`). After a
   boss falls, `cash_out` redraws the boss and the two skip tags and the shop voucher was drawn
   at the boss's `end_round`. v4 hides them until the game legitimately shows them:
   * next ante's boss (`global_ids[GID_BOSS]`, the boss flag columns, the Eye/Mouth lock mask):
     hidden in the whole post-boss window = Shop AND PackOpen with all three blinds Upcoming
     (v3 hid it in Shop only; a pack opened there leaked it). Exact complement of
     `Game::blind_requirements().boss_known` in those states (tested). RoundEval right after the
     boss still shows the just-defeated boss (public);
   * next ante's skip tags (`global[G_TAG_SMALL/G_TAG_BIG]`): hidden in the same window, shown
     again at BlindSelect;
   * shop voucher id (`global_ids[GID_VOUCHER]`): only in Shop / PackOpen (the shop voucher row
     itself is unchanged). In v3 it was visible from the first BlindSelect.

   Documented caveat: the real game's Run Info > Blinds tab (`G.UIDEF.current_blinds`) reads
   `blind_choices`/`blind_tags` directly, which `cash_out` has already replaced, so a human CAN
   look the next boss and tags up during the post-boss shop. The hide is the conservative choice
   (v3 already hid the boss in Shop), not a fairness requirement; revealing them in the shop is a
   one-line change if the maintainers prefer the human-equivalent view.
2. **Skip mask** (`mask_unmodeled_skips`): `A_SKIP_BLIND` is masked when the offered tag is not
   modeled by the engine (`balatro_engine::game::tag_is_modeled`; the list is re-exported as
   `core::MODELED_SKIP_TAGS` and `env_spec()["MODELED_SKIP_TAGS"]`). The engine models all 24
   tags since the tag pass, so the mask is inert today. Nets trained before that pass (run6c,
   `v4a`) never saw a skip offered for the 16 tags that used to be no-ops.
3. **Move budget** (`move_budget`), see the config table.
4. v4 also folds EVERY face-down hand card into `deck_remaining` / `deck_aux` / `deck_mods`
   (v3 folded only the first 16 hand slots; found by the determinize-invariance test on a
   23-card hand).

### Large numbers (endless play, antes beyond 8)

Specified and proven in the development log section 10 ("Endless and huge numbers: fidelity").

* **Requirement.** `get_blind_amount` is bit-exact with the real game from ante 1 to 60 (all three
  scalings; Plasma's `ante_scaling` 2 and every boss multiplier on top). The requirement stays finite to
  ante 38 (4.5e288 at scaling 1, 1.8e289 at scaling 3; Violet Vessel / Plasma multiply it by 6 / 2) and is
  **NaN from ante 39 on** (the formula overflows to inf, then `inf % inf` is NaN). The round test is
  `chips - blind >= 0` (`balatro_engine::game::round_cleared`), which is false for NaN: from ante 39 no blind
  can be cleared, whatever the score (the run dies when the hands run out; Mr. Bones cannot save it).
* **Observations are finite for every f64.** `spec::l2` saturates (`+-inf` -> `+-1024`, NaN -> 0) and is
  bit-identical for every finite input; blind-requirement features use `l2_req` / `lg16_req` (NaN saturates
  HIGH, "never clearable"); `PV_L_REMAINING` / `PV_L_ANTE_LEFT` read infinite for a NaN gap; `G_CHIPS_RATIO`
  is 0 for a NaN requirement or NaN ratio. `lg16` / `slog` clamp at 1e300 as before, so inf and 1e300 share a
  value and `PV_OVERFLOW` tells them apart. Normal-range values and the golden digests are unchanged.
* **Rewards are finite for every f64.** `score_coef * ln1p_sat(chips)` (inf -> ln(1 + f64::MAX) = 709.78,
  NaN -> 0; `0 * ln(1 + inf)` was NaN), `loss_frac` uses the same saturating log and skips a NaN or inf
  requirement (an unclearable round earns no loss credit), `money_coef` ignores a non-finite dollar delta.
* **No per-ante margin column.** `PV_BEST_L_SCORE` and `PV_L_REMAINING` / `PV_L_REQ_*` are already
  `log2(1+x)/16` in the same unit, so the margin is their difference; a new nonzero column would have changed
  every golden digest. The flags above cover the range where those columns saturate.

### Tests and numbers

* `cargo test --release` in `engine-py/`: `tests/obs_v4.rs` (fidelity + fairness: `sub_play`
  and `g_pv` equal an independent recomputation on 5203 SelectingHand states incl. 425 with
  face-down cards; determinize invariance of EVERY v3 and v4 field on 10416 random states, all 15
  decks, stakes 1 and 8, 272 face-down states, 1129 post-boss shops, 243 post-boss packs; leak
  tests; skip mask; move budget; Loyalty vs the engine's X4; stickers; payout),
  `tests/golden_digest.rs` (two fixtures over the same 684 episodes: v3 byte-identical, v4 new
  and folding the six new arrays + the move counter), `tests/vec_tests.rs` (both versions),
  `tests/huge_numbers.rs` (inf / NaN / 1e300 through `obs()` and the packed `obs_into` row in every
  state, rewards with `score_coef` 0 and overflowed chips, the saturating helpers bit-identical to the old
  formulas on 2M finite inputs), `tests/endless_env.rs` (an `endless` env run, Red and Plasma, from ante 1
  through the ante-8 win to the dead end at ante 39: win bonus once, finite rewards and rows throughout).
* `python -m pytest python/tests -q` (set `BALATRO_CKPT` for the real-policy traces): dict API ==
  array API for every field in both versions (`test_array_equivalence.py`, `test_death_pack.py`),
  config/layout/clone-restore in `test_obs_v4.py`.
* `python python/bench_obs_v4.py --ckpt CKPT --n 512 --threads 6`: env-only cost on a realistic
  policy trace (v3 / v4 no-preview / v4 preview); `cargo run --release --example bench_obs_v4`:
  single-thread cost per SelectingHand state.
* `python python/policy_v4_divergence.py --ckpt CKPT`: the unchanged policy on v3 vs v4 buffers
  (identical actions until a v4 behaviour change legitimately diverges, and where).

## Start kits (`start_kit`, `kit_panel.py`)

A run can start already holding items. Two uses: **audit** (start with item X and measure how
much a checkpoint's result changes against the same seeds without it: an item with no gain is
one the net cannot use) and **practice** (a share of training episodes starts with a random
kit, so the net sees rare items and late antes at hard stakes). Evaluation always uses real
starts (`train_v3.py` strips `start_kit` from its periodic eval config).

The engine side (`balatro_engine::start_kit`, `Game::new_run_kit`) reproduces the real game's
Challenge-mode start (`Game:start_run`, game.lua:2063-2100) for `jokers` (id, edition,
eternal), `consumeables`, `vouchers` and a starting-money delta (the `rules.modifiers`
`dollars` modifier). Order of operations as in the Lua: the deck's own starting items first;
kit vouchers are marked used BEFORE the first shop voucher is drawn (the draw changes); the rest
runs as events after `start_run` returns (`add_joker` then `set_eternal` - a no-op for a joker
that is not `eternal_compat`; consumables through the same `add_joker`; each voucher through
`Card.apply_to_run`). The joker / consumable slot limit is NOT checked (the Lua does not): a kit
may hold more than the slots; the run then cannot buy until it sells. The kit is ordinary game
state, visible through the usual joker / consumable / voucher observation (caps: 10 jokers,
4 consumables). Proof: `engine/tests/start_kit_parity.rs` replays 399 oracle traces (synthetic
challenge tables, six to twelve blinds each, shops included) - every joker, voucher (tier-2 with
its tier-1), consumable, edition, eternal, kits of 0-5 jokers, kits over the slot limit, all
stakes and all fifteen decks, a randomized fuzz group, Orbital Tags skipped after a Hieroglyph
start; `KIT_FIXTURE=<tsv>` replays another trace file and lists its divergences; the full audit of the `G.GAME.challenge` reads and the documented departures
are in the development log section 12.13.

```python
# explicit: the same kit in every episode
cfg = {"obs_version": 4, "start_kit": {
    "jokers": ["j_baron", {"id": "j_mime", "edition": "negative", "eternal": True}],
    "vouchers": ["v_paint_brush"],            # a tier-2 voucher: list its tier-1 first
    "consumables": ["c_fool"], "dollars": 10}}
# sampler: a kit per episode, drawn from a hash of the episode seed (never from the game's
# RNG streams): the same seed and config always give the same kit, so a replayed seed in the
# hard-seed pool replays its kit, and every kit episode is a real game from a legal start
cfg = {"obs_version": 4, "start_kit": {
    "prob": 0.3,                              # share of episodes with a kit (rest: plain starts)
    "n_jokers": [1, 2, 2, 1],                 # weights over the number of jokers: 0, 1, 2, 3
    "n_vouchers": [3, 1],                     # weights over 0, 1 sampled vouchers (a tier-2 brings its tier-1)
    "n_consumables": [1, 1, 1],               # weights over 0, 1, 2 consumables
    "dollars_max": 15,                        # money delta uniform in 0..=15
    "ante_shift_vouchers": False}}            # default False: no Hieroglyph / Petroglyph in a sampled kit
be.start_kit_for_seed(seed, cfg["start_kit"], deck="red")   # the kit (explicit form) or None
be.episode_kit(seed, cfg)                     # same, from a whole env config (applies deck_mix)
be.kit_items()                                # jokers / vouchers / consumables with rarity and cost
```

Sampler rules: jokers distinct and uniform over every joker the engine implements (all
rarities, legendary included), no stickers, no editions; vouchers uniform over the 30 that do
not move the ante (a sampled tier-2 brings its tier-1 first; Hieroglyph / Petroglyph start the run
at ante 0 / -1 with a hand or discard less, which is free progress and not a legal start - put
`"ante_shift_vouchers": true` in the sampler to draw them anyway, or name them in an explicit kit); consumables uniform over tarot / planet / spectral;
counts are capped to a legal start (the deck's joker slots, +1 with Antimatter; its free
consumable slots, +1 with Crystal Ball). An episode whose draw comes out empty is a plain start.
`balatro_env.start_kit_for_seed` labels episodes in tools and logs; `train_v3.py` logs a
`[kits]` line at the `[stakes]` cadence (share of kit episodes, win rate and mean ante of kit
and plain episodes). `evalkit.py --env-json '{"start_kit": ...}'` passes a kit through.

**Audit tool** `python/kit_panel.py`: for a checkpoint, a stake and a panel, one plain baseline
run and then one run per item with an explicit one-item kit (every joker, every tier-1 voucher,
every tier-2 voucher together with its tier-1), paired by seed. One CSV row per item: n, win and
`d_win` with a 95% interval, `d_ante`, `d_blinds` with intervals, rarity and cost from the
engine's catalog (`kit_items`). Resumable (one rows file per item under `<out-dir>/rows/`),
GPU-capped (`--vram-fraction`, default 0.2), env threads <= 4. `--items j_baron,v_hone` (or a
group: `jokers`, `vouchers`, `tier1`, `tier2`, `consumables`, `all`) filters; `--kit-json
'{"jokers": [...]}' --label NAME` runs one arbitrary multi-item kit; `--rerun KEY,..` redoes
items; `--summarize-only` rebuilds `panel.csv`. Hieroglyph / Petroglyph lower the ante at the
start (`ante_shift`), which also hands the run three cheap blinds per step: read `d_ante_adj` /
`d_blinds_adj` for those two.

**Read the joker rows with the control.** A net that never held a start joker may sell it at
its first action (the v4b net does, in practically every game): the row then measures the
sell value in cash, not the joker. `sold_first` / `held_b1` report what became of the joker
(sold at the first action / still owned when the first blind was cleared), `--cash-controls`
adds the money-only kits `cash_1`..`cash_10` (`cash_controls.csv`) and the `*_vs_cash` columns
(the item against the cash its sale is worth: the joker's own effect; the headline columns compare
with a LINE fitted through the ten controls at the sell value, `cash_mode` = `fit`, because one
control run is a noisy sample of what k dollars buy; `*_vs_rawcash` is the old comparison with
the single control of that sell value), `--protect-kit` makes the
kit joker unsellable (a diagnostic: a net that wants to sell at every state is then pushed to
its second-best action everywhere). `python kit_panel.py --report panel.csv --metric
d_win_vs_cash` prints the markdown summary (largest / smallest 20, null and negative items,
Spearman with cost and rarity). Results of the first panel: `benchmarks/kit_panel/`.

## Semantic descriptor tables (`desc_*`)

Static per-item vectors that state what a catalog item does (probe fingerprint of the
engine's own joker code + Lua-cited flags; docs/DESCRIPTORS.md). Built lazily, once per
process (~1 s), bit-identical across runs and threads; no env state involved.

```python
cat, cols   = balatro_env.desc_catalog()   # float32 [CATALOG_SIZE + 1, D]; row i = catalog id i, row 0 = padding
blind, bcol = balatro_env.desc_blind()     # [N_BLINDS + 1, Db]  (blind id, 1-based)
tag, tcol   = balatro_env.desc_tag()       # [N_TAGS, Dt]
vouch, vcol = balatro_env.desc_voucher()   # [N_VOUCHERS + 1, Dv] (1-based voucher index)
balatro_env.desc_catalog_blocks()          # [(class, start, end)]: b/j/c/v/p/m column blocks, class-disjoint
balatro_env.desc_columns("joker")          # [(column, group)]; also consumable/voucher/booster/enhancement/blind/tag/catalog
balatro_env.desc_deviations()              # engine-vs-Lua deviations the probes exposed
```

`python/descriptors.py` wraps them (`torch_tables()`, `alive_columns()`, `audit(key)`, CLI
`--audit KEY` / `--report` / `--write-docs`). Audit CSVs: `docs/descriptors/*.csv`
(regenerate: `cargo run --release --example desc_dump -- --csv ../docs/descriptors` in `engine/`).
Tests: `cargo test --release --test descriptors` (engine) and `python/tests/test_descriptors.py`.

## Training and evaluation on a local machine

Two thin venvs sit on conda base (which supplies CUDA torch): `.venv-gpu` is the
dev env (`maturin develop`), `.venv-run` holds a pinned wheel for long runs so a
dev rebuild never collides with the `.pyd` a running trainer has loaded:

```bash
# from engine-py/, CONDA_PREFIX unset
maturin build --release
uv pip install --python .venv-run/Scripts/python.exe --force-reinstall --no-deps target/wheels/balatro_env-*.whl
```

**Trainer** — `python/train_v3.py` (PPO on the packed array API, CUDA-graph
acting, 1 epoch, hard-seed replay; see its docstring). Always launch through the
supervisor: it waits for memory, restarts the trainer when it yields under
memory pressure (exit code 75) and captures crashes to the run dir.

```bash
# fresh run, observation v4 with the score preview
.venv-run/Scripts/python.exe python/train_v3.py --supervise \
    --run-dir ../training/local/<name> --obs-version 4 --total-steps 1000000000
# warm start a v3 checkpoint into observation v4 (v4 branches start at zero)
... --init-model <ckpt.pt> --obs-version 4 [--no-preview]
```

`--graph-update` replays the PPO micro-batches (forward + backward) from CUDA
graphs: same optimisation step, 1.4-3x faster update, see `docs/GRAPH_UPDATE.md`
(`--micro-batch 1024` is the sweet spot; falls back to eager by itself).

Run dir: `train.log`, `progress.csv` (per update), `eval.csv` + `eval_rows/`
(per-seed rows of every in-training eval), `checkpoints/latest.pt` (with Adam
state), `best.pt`, `crash.log`, `supervisor.log`. Measured on the RTX 5070 Ti with
the d256 net: ~22–26k env-steps/s end-to-end (rollout ~90k/s; the PPO update is
~80% of wall time). Memory: this box runs out of *commit* before RAM — see
`python/resguard.py`.

**Evaluation** — `python/evalkit.py`: loop-guarded greedy play on fixed seed
panels (`SOLVE` continuity reference, `DEV` in-training, `TST` decisions, `FIN`
headlines), truncations reported separately, one row per seed for paired
comparisons.

```bash
.venv-gpu/Scripts/python.exe python/evalkit.py --ckpt X.pt --panel TST --n 2000 \
    --out rows.csv --compare other_rows.csv      # paired delta + flips
# v3 nets on the v3 env need --guard-moves 2 (default); v4 nets / obs_version 4
# have the move budget in the env: --guard-moves -1
```

Reference rows of earlier runs are not published.

## Expert strategy program

`expert/` (crate `balatro-expert`, full write-up in `expert/README.md`) is written
Balatro knowledge plus the engine as a calculator, playing whole runs with zero
training. It reads the game only through `PublicView` (no accessor for draw
order, RNG, face-down identities or future shops/packs/tags/bosses; a test proves
decisions are identical after `Game::determinize`). In the vec env:

```python
act = vec.expert_actions(params=None, kinds=None, active=None)
# dict of the five arrays step_arrays takes (a_type, a_sub, a_ptr, a_tgt, a_ntgt)
# + answered / rule / illegal; kinds: None = all, or ["blind","hand","shop","pack",
# "cashout","consumable","order"]; unanswered lanes have a_type == -1, answered == 0.
vec.step_arrays(act["a_type"], act["a_sub"], act["a_ptr"], act["a_tgt"], act["a_ntgt"])
vec.expert_take_records()   # finished games: seed, loss digest, rule histogram
be.expert_param_specs(); be.expert_rule_names()
```

CPU-only panel driver `python/expert_eval.py` (evalkit-format rows, paired
`--compare`), pure-Rust twin `cargo run --release --example esp_panel` (same games,
no Python), tests `tests/expert_tests.rs` and `python/tests/test_expert.py`.

## Spec deviations (documented)

- **Shop obs is 9 rows** (6 card slots + voucher + 2 packs) instead of the
  spec's `[8, F_SHOP]` sketch — fixed block layout so the voucher and packs
  have stable positions.
- **Action 16 (rearrange_hand) is reserved and always masked.** The real game
  has a player-controlled hand order (the left-to-right arrangement decides the
  scoring order of played cards, the order of held-card effects and which card
  Death copies); it lasts until the next draw re-sorts the hand. The engine models
  it (`Game::rearrange_hand`) but the env does not expose a rearrange action: the
  choice is delegated to the engine through the `auto_card_order` and
  `ordered_targets` config keys (this is the agent delegating a free player action,
  not a rule change), so the net does not own the arrangement.
- **move_joker is env-side** (permutes `Game::jokers` + `joker_meta`
  directly; both are public) — the engine has no reorder API.
- Unlock profile IS configurable via `unlock_mode` (fresh/full/random, see
  above) through the engine's profile injection path. All 15 decks and stakes 1-8
  are configurable (`deck`, `stake`, `deck_mix`, `stake_mix`). The 16 locked tier-2
  vouchers and the 5 gated tags are part of the profile from `obs_version` 5.
- VecEnv allocates fresh numpy arrays per step (no caller-provided
  buffers yet); rayon parallelism is in, zero-copy is future work.

## Skip tags and free packs

All 24 skip tags are modeled (`balatro_engine::game::tag_is_modeled`), so
`skip_blind` is legal whenever a Small / Big blind is on deck. A booster tag
(Charm / Meteor / Ethereal / Standard / Buffoon) opens its free pack straight
from the blind-select screen: the state becomes `PackOpen` (the usual
`pack_mask` / `skip_pack` actions) and returns to blind select when the pack
closes; further booster / Boss tags then fire in turn. The shop voucher row
(6) shows the front voucher; Voucher-Tag vouchers are shown in the unused card
rows 4 and 5 as voucher-kind rows and are bought with the ordinary `buy` action
on that row, so the agent picks the redemption order. Director's Cut / Retcon boss
rerolls: below obs_version 5 the env has no action for them, so it masks both vouchers
out of the buy mask (the agent would only waste $10); at obs_version 5 both are buyable
and action 17 `reroll_boss` is legal exactly while the real Reroll Boss button is on.


## Env revision 5 (`obs_version: 5`)

Revision 5 = revision 4 plus the content and information the handicap audit of 2026-11-21
(the development log sections 19, 21 and 23) found a human has
and the net did not. With `obs_version` 3 or 4 nothing changes: the committed golden digests
(`golden_digest.tsv`, `golden_digest_v4.tsv`, `golden_digest_v4_prewindow.tsv`) are the originals,
row for row, and the new arrays are all zero. `golden_digest_v5.tsv` is the same episode matrix
at revision 5.

| area | what revision 5 does | proof |
|---|---|---|
| tier-2 vouchers | `unlock_mode` also draws which of the 16 locked vouchers the profile has (`catalog::unlockable_voucher_keys`, same stream, the joker bits of every seed unchanged); `full` = a fully unlocked veteran profile. A tier-2 voucher still needs its tier-1 voucher redeemed in the run. The net sees the bits in `g_r5[R5_VOUCHER_UNLOCK..]` | `tests/rev5_parity.rs` replays `engine/tests/fixtures/rev5_vectors.tsv` (LuaJIT oracle, `tools/rev5_parity`) |
| gated skip tags | the 5 tags whose pool entry needs a discovered center (Rare, Negative, Foil, Holographic, Polychrome) get a discovered set from the same draw; bits in `g_r5[R5_TAG_DISCOVERED..]` | same fixture |
| boss reroll | action type 17 `reroll_boss`, no arguments, legal exactly when `Game::can_reroll_boss()` (blind-select screen, $10 above `bankrupt_at`, Director's Cut once per ante or Retcon); Director's Cut and Retcon are buyable; `g_r5` shows both vouchers, the rerolled flag and whether a reroll is still allowed | same fixture (120 paid rerolls with the boss stream's value compared) |
| next boss and tags | in the shop (and a pack opened in it) right after a boss falls, boss id, boss flags, both skip-tag one-hots and `g_pv[PV_BOSS_KNOWN]` / the boss requirement are shown, as Run Info shows them | Lua: `cash_out` redraws them (button_callbacks.lua:2948-2954), `G.UIDEF.current_blinds` reads them; `tests/rev5_env.rs` |
| Orbital tag | `g_r5[R5_ORBITAL_SMALL / _BIG]`: one-hot of the hand the tag on that blind levels; in the post-boss shop the hand the next blind-select screen will draw, computed on a clone of the RNG (`Game::orbital_choices_shown`) | fixture rows `run_info` |
| shop playing cards | `tok_r5` rows 0..9: rank, suit, enhancement, edition of a playing card on offer (Magic Trick / Illusion; shop cards carry no seal) | `tests/rev5_env.rs` (the row equals the card the purchase delivers) |
| shop To Do List | `shop_x[:, SX_TODO_HAND]` (and `pack_x`) = (hand index + 1) / 12 | same test (equals the bought joker's hand) |
| deck view | modified-card rows also carry perma chips (Hiker), debuff and The Pillar's mark; a card whose only change is Hiker chips counts as modified; the list continues in `tok_r5` rows 9.. (72 more rows); `g_r5[R5_DECK_MODS_TOTAL / _OVERFLOW]` count all of them | same test |
| discard pile | `g_r5[R5_DISCARD_REMAINING..]` (52 rank/suit counts) and `[R5_DISCARD_AUX..]` (19, like `deck_aux`) over the discard pile (`[R5_DISCARD_AUX]` itself is the count of cards seen divided by 52), without the cards discarded face down this round (the real "remaining" view keeps those among the remaining cards until the round ends: `ability.wheel_flipped`) | same test |
| The Psychic | the play mask no longer raises the minimum size to 5 (a smaller play is legal and scores 0, blind.lua:519-527); the exact preview follows (`Game::psychic_steer`), the short play reads as `SP_REJECTED` | `rev5_play_vectors.tsv`, `tests/rev5_parity.rs` |
| Aura | a face-down card may be the target (its edition is hidden); if it already has one the real Use button is inactive, so the env treats the step as a no-op (no state change, the step is spent) instead of an engine rejection | same fixture (face-down targets, 40 Aura rows) |

Layout: two new float arrays appended to the packed row, `g_r5 [G_R5_LEN]` and
`tok_r5 [R5T_ROWS, F_CARD]` (`spec.rs` has every column constant, `env_spec()["R5"]` exports them),
plus the reserved `shop_x` / `pack_x` column 3. Every size is a constant; nothing is hard-coded in
Python. The packed row is 3193 floats wider than revision 4's at every revision (`OBS_F` 10212 -> 12453 with
`g_r5` and `tok_r5`, -> 13405 with the reach and capacity array `x5`; zeros below revision 5), so a trainer that
only runs revision 3 or 4 can slice `[:, :10212]` (the revision-4 width) as before.
`action_type_mask` is 19 wide at every revision (entries 17 and 18 are false below revision 5).

`info()` carries `unlock_voucher_keys` and `discovered_tag_centers` at revision 5.

Leak tests: `rev5_env.rs::the_revision_5_observation_reads_public_state_only` checks that the revision-5
observation does not change with the draw order, with which card hides behind a face-down slot, or
with the RNG's future, with one stated exception: the Orbital hand of a tag on offer before its
blind-select screen is built is a draw the player can trigger by opening Run Info, so it is allowed to
read the stream (24 columns, only while an Orbital tag is on offer).

**Revision-5 defaults of the card-arrangement keys.** Revision 5 means all three handicap packages: it
switches on `auto_card_order` (the engine seats the best played / held card order before every play, and the
`sub_play` rows show each subset under its own best arrangement) and `ordered_targets` (the last of two Death
targets is the copied card). `EnvConfig::with_obs_version` and `lib.rs::parse_config` set both to
`obs_version >= 5` unless the config names the key (`{"obs_version": 5, "auto_card_order": false}` is the revision-5
env with the fixed order); revisions 3 and 4 keep them off, bit for bit. Proof: `tests/rev5_card_order.rs`, the
re-recorded `golden_digest_v5.tsv` (the development log section 24). With reach, the card the net named by window
slot is the card played; the engine then seats the best order of those REAL cards, so what a window row shows is what
the play scores. A deployment against the real game has to drag the same arrangement (section 23.7).

Policy: `BalatroPolicy(obs_v4=True, obs_r5=True)` adds zero-initialised branches (`r5_*`: the `g_r5`
vector into the global token, shop playing-card rows into the shop tokens, the extra modified-card
rows into the deck pool) and two more rows in the type head (reroll_boss, reach; 19 in all). It also
runs the larger token layout of "Env revision 5: reach and capacity". `policy.load_r4_checkpoint(policy, state)`
loads a revision-4 checkpoint into it (type head padded with zero rows, token-slot embedding widened); on
revision-5 observations with the new columns zeroed and the new actions masked it gives the same trunk,
log-probabilities, entropy, value and greedy actions (`python/tests/test_rev5_policy.py`,
`python/tests/test_rev5_reach.py`). Nets built without `obs_r5` keep their 17-wide head and ignore the
new arrays and mask entries. `train_v3.py --obs-version 5` builds and warm-starts
(`--init-model` accepts a revision-4 checkpoint), `evalkit.py --obs-version 5` runs any checkpoint in revision 5;
`evalkit.run_panel` raises the env to revision 5 for an `obs_r5` net, so `kit_panel` and `tactics_eval`
work with revision-5 nets unchanged. `autopsy.py` and `shop_oracle.py` are revision-4 tools (they hard-code
`obs_version: 4` and read the revision-4 board) and now refuse an `obs_r5` net with a message instead of
playing another game than evalkit does. The benchmark scripts that hard-code
`obs_version: 4` (`bench_*`, `graph_update` self-test, `expert_eval`) are revision-4 tools and were not changed.

Regenerating the oracle fixtures: `BALATRO_SRC=<.../vendor/balatro_src/> sh tools/rev5_parity/regen.sh`
(about 4 minutes; `rev5_vectors.tsv` and `rev5_play_vectors.tsv`).

## Env revision 5: reach and capacity (`obs_version: 5`)

The audit entries "Hand window: only the 10 highest-ranked hand cards can be played or discarded" and
"Entity caps" (the development log sections 19 and 21). Revisions
3 and 4 are untouched (golden digests `golden_digest.tsv`, `golden_digest_v4.tsv`,
`golden_digest_v4_prewindow.tsv` are the originals; `golden_digest_v5.tsv` was regenerated, see the log).

### Reach

The play / discard head keeps its 637 exact previews over the 10-slot window. The new action type 18,
`reach` (`A_REACH`, `Action::Reach(p, s)`; array encoding `a_type 18`, `a_tgt = [p, s, -1]`, `a_ntgt 2`;
dict `{"type": 18, "cards": [p, s], "slots": "window"}`), is the equivalent of a human dragging a card
next to the others. Exact semantics:

* `p` and `s` are WINDOW-SPACE slots (what the hand tokens, `card_mask` and `a_sub` index). `p` must be a
  held card outside the window (`HAND_WINDOW <= p < hand length`), `s` a window slot
  (`s < HAND_WINDOW`) that does not hold the Cerulean Bell's forced card.
* The two slots EXCHANGE their cards. The brought-in card is now hand token `s`, the displaced card sits in
  slot `p`, where the brought-in one was. The same `reach(p, s)` again undoes it, which is how a displaced card
  is brought back. The net chooses both slots (two picks of the hand-target head: outside card, then window card).
* Legal only in SelectingHand with a hand longer than the window, and at most `REACH_MAX = 5` times in a
  row. Hands of 10 or fewer cards never see it: the mask entry is false and every observation, mask and
  action is what it was. Any other action (play, discard, consumable, sell, ...) clears the arrangement and its
  counter: the budget is "five reaches before the next real action", enough to bring five cards in. `g_x`-style
  column `x5[G + X5G_REACH_LEFT]` shows the reaches left / 5, `X5G_OUTSIDE` the cards outside the window / 16.
* After each reach the observation is rebuilt: hand tokens, `card_mask`, `card_forced_mask`, all 637 `sub_play`
  rows (the exact preview of the real cards behind each window row, as with the Cerulean permutation), the
  pace columns. Consumable and pack-card targets are hand tokens and are NOT window-limited (they could
  already reach all 16 tokens; now all 32).
* Reaching changes only what the policy addresses. The engine's hand order is untouched and a play still
  scores in hand order (the real game sorts highlighted cards by screen position, which is hand order),
  so `Action::Play(window slots)` is translated to the same real positions `Game::play` takes, sorted
  ascending. The scoring ORDER of the cards played is not part of the reach: at revision 5 the engine seats the best
  one itself (`auto_card_order`, see above).
* The arrangement is state of `EnvCore` (`reach`, part of `clone_state` / `restore_state`), the permutation is
  `core::HandPerm::of_game_with_reach` = the Cerulean swap, then the reach swaps. `legal_actions()` lists
  every legal `Reach(p, s)` LAST (so the first-legal fallback never lands on one) and enumerates plays and
  discards over the first 16 cards only (the full set of a 32-card hand is ~240k subsets); the masks and
  `validate` accept any card.

Proof: `tests/reach_env.rs` (all 462 five-card combinations of an 11-card hand, all 792 of a 12-card hand and
250 random ones for every hand size up to 32 are playable after at most five reaches and the play equals the
engine playing those cards directly: chips, dollars, hands left, the hand after the draw; the preview rows follow;
the forced card cannot be displaced; the budget; revisions 3 and 4 never offer it) and `tests/reach_parity.rs`
(780 rows of the REAL game with 11-32 card hands: plays, discards and Strength / Hanged Man / The Death aimed at
cards anywhere, 462 of them on cards outside the window and 207 past the old 16 tokens, replayed through the
env with reach swaps; fixture `engine/tests/fixtures/reach_vectors.tsv`, generator `tools/reach_parity/gen_vectors.lua`,
LuaJIT; every column of every row matches. Teeth: without the swaps the replay fails, a revision-4 env cannot
express the rows).

### Capacity

| | revisions 3 / 4 | revision 5 |
|---|---|---|
| hand tokens | 16 | 32 |
| jokers | 10 | 24 |
| consumables | 4 | 16 |
| Voucher-Tag vouchers shown | 2 (shop rows 4, 5) | 8 |
| play window | 10 | 10 (+ reach) |

The rows past the old capacities live in ONE new float array `x5 [X5_LEN = 952]` (hand rows 16.., joker rows
10.. with their `jokers_x` rows, consumable rows 4.., shop rows for the voucher rows past the first two, and 8
global columns), one id array `x5_id [32]`, one bool mask array `mask_x5 [90]` and one bound array
`use_target_bounds_x5 [12, 2]`; `env_spec()["X5"]` exports every offset. Everything above is zero-padded and
masked: absent rows are neither tokens nor targets. The v3 / v4 arrays keep their width, the normalisations
of the global columns (`/ 16`, `/ 10`, `/ 4`, `J_POS = i / 10`) keep their scale and may exceed 1.0 on large boards,
so a revision-4 net sees the same numbers on small boards. `x5[G + X5G_CLIP_*]` counts the cards that did not
fit even now (hand cards past 32, jokers past 24, consumables past 16, Voucher-Tag vouchers past 8), so the
net (and a test) can see a clipped board. The voucher rows: Buy index `N_SHOP + r` (rows 9..14) buys
the voucher in `x5` shop row `r` (the third and later extra vouchers).

Sizes were chosen from `cargo run --release --example capacity_study -- 3000 2` (3000 games per sample,
endless, 15 decks, 8 stakes, every unlock; the development log section 22 has the table). Largest boards
seen: hand 28, jokers 21, consumables 21 (Perkeo sample), extra vouchers 3, pack cards 5, shop cards 4. Share
of states that still exceed the new capacity: 0 in the natural and the stress samples, and 0.05% of the Perkeo
hoard sample for consumables (above 16); at the old capacities 32.6% of that sample, and 0.8% of the stress
sample (jokers above 10), would have been clipped. Pack cards (at most 5) and shop card rows (at most 4 + voucher +
2 packs) cannot exceed their rows in the real game and are unchanged.

`kit.rs` (start kits) still validates against the old counts (10 jokers, 4 consumables): a kit is a start state,
not an observation limit.

### The net

`BalatroPolicy(obs_v4=True, obs_r5=True)` uses the revision-5 layout: tokens `hand(32) | jokers(24) |
consumables(16) | shop(15) | pack(5) | global(1)` = 93 slots (`policy.Layout`, `policy.R5_LAYOUT`), groups
contiguous and in the old order. `BalatroPolicy._merge_r5(obs, masks)` (called by `forward`) concatenates the
env's base arrays with their `x5` rows, so the heads address 32 hand tokens (the hand-target head, now also the
reach head: step 0 over the outside cards, step 1 over the unforced window cards, query context from the learned
`r5_reach` vector), 24 jokers, 16 consumables and 15 shop rows through the pointer heads (widest window 24).
`pos_emb` has 93 rows; `policy.adapt_state_dict` / `load_r4_checkpoint` widen a 45-slot checkpoint (the added slots
copy the last slot of their group, the added voucher rows the voucher row). `k_buckets` is
`(16, 24, 32, 45, 64, 93)` for the revision-5 net (`(16, 24, 32, 45)` before); `pick_k(count, policy.k_buckets)`,
`token_counts_np` (it counts the `x5` rows when present), `PackedActor`, `GraphActor`, `PPOUpdater` and `evalkit`
use the net's own buckets, so the common state (median 9-13 present tokens, 99th percentile 17-26 across the
three self-play samples; at most 43 seen) still runs the transformer on 16-32 slots, never on 93 unless the board needs them.

Cost (CPU, no GPU measured; `python/bench_r5.py`, numbers in the development log section 22): the packed row
grows by 952 floats (+7.6% over revision 5 before this change), the env step by about 2% (revisions 4 and 5 are
within noise of each other at 9.4 and 9.6 microseconds per step, 256 envs, 4 threads), and a revision-5 net's
`act_packed` forward is 13-19% slower than the revision-4 net's at typical boards (K = 16): the token builders and
heads run over 93 slots, the transformer and the attention pooling over the present ones.

Tools: `train_v3.py --obs-version 5` and `evalkit.py --obs-version 5` run end to end on CPU (`evalkit.py --device
cpu`; checked with 8 envs, a few hundred steps of training and an 8-seed eval, and a revision-4 warm start). Revision-4-sized
assumptions remain in `autopsy.py` and `shop_oracle.py` (both refuse an `obs_r5` net), `evalkit.py`'s `track_joker_id` / `protect_joker_id`
(first 10 joker slots) and the benchmark scripts that hard-code `obs_version: 4`; `kit_panel.py` and `tactics_eval.py`
read no board arrays (they go through `evalkit.run_panel`).

Regenerating the real-game fixture: `cd tools/headless_oracle; BALATRO_SRC=<.../vendor/balatro_src/> RCH_N=6 luajit
../reach_parity/gen_vectors.lua > ../../engine/tests/fixtures/reach_vectors.tsv` (about 2.5 minutes, one process).
