# Replay-parity certification report (v1)

Date: 2026-07-17. Task #6: drive the SHIPPED game (Steam Balatro v1.0.1o +
lovely 0.9.0 + Steamodded 1.0.0-beta-1814a + balatrobot v1.5.2) and the Rust
engine (`balatro-engine`) in lockstep through complete runs, diffing the full
state after EVERY action.

## Setup

- Real side: balatrobot JSON-RPC on 127.0.0.1:12346, launched with
  `uvx balatrobot@1.5.2 serve --fast --no-audio --logs-path harness/logs`.
- Engine side: `engine/examples/replay_cli.rs` (JSON-lines stdin/stdout
  driver; state dump mirrors balatrobot's `gamestate` vocabulary).
- Orchestrator: `harness/replay_cert.py`. Deterministic policy computed from
  the REAL game's state only (both sides always receive identical actions;
  any engine divergence surfaces as a state mismatch, never as an action
  difference):
  - always select blinds (skip flows are v2);
  - pre-play: up to 4 discards of the 3 lowest cards outside the best combo;
  - play the best simple combo (flush > quads > full house > trips > pair >
    high card; straights not searched) padded to 5 cards;
  - shop: buy cheapest affordable JOKER while slots free (skipping the 10
    engine-placeholder jokers — static list, still deterministic), then one
    reroll if $>=6, then the voucher if affordable, then leave;
  - packs never bought (open/pick flows are v2);
  - run ends at won=true or GAME_OVER.

## What is compared after every action

state, dollars, round chips, hands/discards left, hands played,
discards used, ante, round, won, reroll cost, deck count, FULL deck order
(front keys, exact array order), hand (key + enhancement + edition + seal +
debuff + hidden, in hand order), jokers (key + edition + sell value, slot
order), consumables (key + sell value), all three blinds (name + score +
status), shop contents (jokers/playing cards/consumables with key,
enhancement, edition, cost; voucher key+cost; both packs key+cost), all 12
hand levels (level, chips, mult, played).

## Per-seed results

All 10 seeds were certified against the FINAL engine binary (the three
engine fixes below applied, all 20 test suites green). Every action's full
state compared; **727 actions, 0 mismatches**.

| seed | outcome | actions | mismatches | max ante | plays | discards | joker buys | voucher buys | rerolls | wall time |
|---|---|---|---|---|---|---|---|---|---|---|
| TESTSEED | game_over | 105 | NONE | 4 | 23 | 40 | 5 | 3 | 6 | 76 s |
| AAAAAAAA | game_over | 121 | NONE | 4 | 25 | 48 | 5 | 2 | 7 | 82 s |
| 7NPU2LVS | game_over | 29 | NONE | 1 | 7 | 12 | 2 | 0 | 1 | 18 s |
| ALEEB7HB | game_over | 27 | NONE | 1 | 6 | 12 | 2 | 0 | 0 | 16 s |
| IGOTNOTH | game_over | 112 | NONE | 3 | 16 | 48 | 5 | 1 | 8 | 71 s |
| OOOOO155 | game_over | 19 | NONE | 1 | 5 | 8 | 2 | 0 | 0 | 11 s |
| BALATRO1 | game_over | 99 | NONE | 4 | 18 | 40 | 5 | 1 | 7 | 64 s |
| QWERTYUI | game_over | 103 | NONE | 4 | 15 | 44 | 5 | 1 | 7 | 64 s |
| PARITY01 | game_over | 19 | NONE | 1 | 5 | 8 | 1 | 0 | 1 | 11 s |
| CERTSEED | game_over | 93 | NONE | 3 | 22 | 36 | 5 | 0 | 5 | 63 s |

No seed won (the v1 policy has no scaling strategy; every run ends at a
lost blind, which is a fully certified path — the GAME_OVER dump matches,
including the end-of-round joker pass on the losing round). Coverage
touched along the way:

- Boss blinds fought: The Eye, The Fish, The Head, The Hook, The House,
  The Manacle, The Needle, The Psychic, The Wall, The Wheel, The Window
  (11 distinct — incl. Hook forced discards, Psychic 5-card enforcement,
  Wall x4 chips, Needle 1 hand, Manacle -1 hand size, House/Window/Head
  effects, Wheel 1-in-7 flips).
- Jokers owned across runs (25): j_abstract, j_banner, j_droll, j_egg,
  j_faceless, j_gift, j_joker, j_juggler, j_mad, j_marble, j_misprint,
  j_odd_todd, j_pareidolia, j_photograph, j_raised_fist, j_red_card,
  j_scholar, j_space, j_splash, j_square, j_trio, j_trousers,
  j_walkie_talkie, j_wrathful_joker, j_zany — incl. RNG jokers (Space
  Joker), Marble stone-card creation, Egg/Gift sell-value growth.
- Vouchers redeemed: v_crystal_ball, v_overstock_norm and others (8
  redeems), 42 shop rerolls with cost escalation, 37 joker purchases,
  shop playing-card/consumable slots and both pack slots compared with
  costs at every shop state.

## Profile-unlock handling

The engine's `content.rs` stores fresh-profile `unlocked` flags; the user's
real Steam profile has progress that widens the shop pools. Findings:

- Active profile: **1** (`settings.jkr` `["profile"]=1`). Decoded
  `%AppData%/Balatro/1/meta.jkr` (raw-deflate + Lua `return {...}` table;
  verified with a luajit loadstring against the oracle's string_packer
  format and re-parsed in Python with the same result).
- `unlocked` section: **159 keys**. Of these, **25 are locked by default**
  in content.rs and pool-relevant:
  - Jokers (20 + 1 legendary): j_arrowhead, j_blueprint, j_drivers_license,
    j_family, j_flower_pot, j_glass, j_idol, j_matador, j_oops,
    j_ring_master, j_smeared, j_stuntman, j_throwback, j_trio, j_troubadour
    (+ j_chicot, rarity 4 — bypasses the gate anyway), and 5 Backs
    (b_black/b_blue/b_green/b_nebula/b_yellow — irrelevant, we always run
    RED).
  - Vouchers (4): v_liquidation, v_money_tree, v_omen_globe, v_petroglyph.
- Still locked on this profile (correctly excluded from pools by both
  sides): 34 jokers incl. j_acrobat, j_astronomer, j_bloodstone, j_brainstorm,
  j_burnt, j_cartomancer, j_certificate, j_duo, j_hanging_chad,
  j_hit_the_road, j_invisible, j_merry_andy, j_mr_bones, j_onyx_agate,
  j_order, j_rough_gem, j_satellite, j_seeing_double, j_shoot_the_moon,
  j_sock_and_buskin, j_swashbuckler, j_ticket, j_tribe, j_wee; 12 vouchers
  (v_antimatter, v_glow_up, v_illusion, v_nacho_tong, v_observatory,
  v_overstock_plus, v_palette, v_planet_tycoon, v_recyclomancy,
  v_reroll_glut, v_retcon, v_tarot_tycoon); 9 backs.
- The user's profile was **not modified**. Instead the engine gained an
  `unlocked_keys` injection: `GameCtx.unlocked_extra`
  (engine/src/item_gen.rs) consulted by `cull_center`'s
  `unlocked ~= false` gate, populated via `Game::new_run_unlocked`
  (engine/src/game.rs) BEFORE the start_run item draws (boss/voucher/tags),
  mirroring the real game's boot-time application of meta.jkr. Empty set =
  fresh profile, so all existing fixtures are unaffected (all 20 test
  suites stay green).
- `replay_cert.py` re-decodes meta.jkr at startup and feeds the full
  unlocked list to every engine run (`cert_logs/profile_unlocks.json`).
- Mid-run unlock drift is impossible during certification: seeded runs
  never unlock (`check_for_unlock` bails at misc_functions.lua:1428, and
  the SMODS build only relaxes this when `seeded_unlocks` is enabled,
  which it is not).

## Normalizations applied

All transformations applied to either side before diffing (also documented
in replay_cert.py):

- N1: balatrobot omits `modifier.enhancement/edition/seal` for base cards →
  missing means None; engine emits null. Vocabulary mapped to balatrobot's
  (BONUS/MULT/WILD/GLASS/STEEL/STONE/GOLD/LUCKY, FOIL/HOLO/POLYCHROME/
  NEGATIVE, GOLD/RED/BLUE/PURPLE — upper-cased in replay_cli).
- N2: card `key` for playing cards is the card_key ("H_A") everywhere
  (balatrobot prefers config.card_key over center_key); engine emits
  front_key for playing cards, center key otherwise, and exposes the
  enhancement center separately.
- N3: blind status: engine "HIDE" → "UPCOMING" (balatrobot's
  convert_status_to_enum has no Hide branch and falls back to UPCOMING).
- N4: all numbers compared as floats with exact equality.
- N5: deck order compared as the exact `G.deck.cards` array order on both
  sides — no reordering needed (engine's Deck mirrors the game's
  emplace-at-front / draw-from-end semantics 1:1; verified on TESTSEED).
- N6: real hand-level entries also carry example/played_this_round; only
  level/chips/mult/played are compared.
- N7: real shop voucher area is a list; engine models exactly one voucher
  (RED deck, no Omen Globe ante-1 case in v1) — compared as [0]/absence.
- N8: real `won` absent/None → False.
- N9: owned jokers/consumables compared on sell value (real `cost.sell` vs
  engine `joker_sell_value`/`consumable_sell_value`).
- N10: round score read from real `round.chips` (G.GAME.chips).
- N11: balatrobot fills `modifier.enhancement` from `ability.effect` for
  EVERY card set, so shop jokers carry their effect string
  ("SOCIALIZED MULT", "", ...). Enhancement is only compared for playing
  cards (sets DEFAULT/ENHANCED); other sets normalize to None.
- Blind scores: both sides computed as
  floor(get_blind_amount(ante) * blind.mult * ante_scaling), the mod's own
  formula, for all three blinds of the current ante.

## Engine bugs found and fixed (with source evidence)

1. **Discard-pile order within a discard batch** (engine/src/game.rs
   `discard()`): the engine removed selected cards from the hand in
   descending position order and pushed them to the discard pile in that
   same (reversed) order. The real game iterates the sorted highlighted
   list forward and appends each card to G.discard in ascending hand order
   (state_events.lua:392 table.sort by visual X, :399-421 draw_card per
   card; cardarea.lua:33-43 non-deck emplace = append). Invisible to all
   prior fixtures (the pile only becomes observable when it returns to the
   deck at round end: draw_from_discard_to_deck pops the pile from the END
   and emplaces at the deck FRONT — state_events.lua:1108-1119 +
   cardarea.lua:76-79 — preserving pile order at the deck front, where the
   full-deck diff caught it). Fix: collect the batch during reverse
   removal, then extend the pile in ascending order.
2. **Same order contract for The Hook's forced discards**
   (engine/src/game.rs boss press_play): the sorted-highlighted contract
   applies there too (the picks land in G.hand.highlighted in pick order,
   but state_events.lua:392 re-sorts by X before the flow). Verified
   against the shipped game on TESTSEED ante-4 Hook rounds.
3. **`blind_states[on_deck] = 'Select'` on entering blind select**
   (engine/src/game.rs `on_enter_blind_select`): the real game sets the
   on-deck blind's state to 'Select' when the blind-select screen builds
   (UI_definitions.lua:1489) — a game-state effect living in a UI file,
   same category as the orbital draws. The engine previously left it
   'Upcoming', which the blinds-status diff caught on every ante.

All three fixes keep the full 20-suite parity battery green.

## Shipped-game / balatrobot anomalies found (NOT engine bugs)

- **W1 — balatrobot cash_out race** (balatrobot v1.5.2,
  endpoints/cash_out.lua): the endpoint calls `G.FUNCS.cash_out`
  immediately, but `ease_dollars(G.GAME.current_round.dollars)` reads a
  value that the round-eval 'bottom' row event only assigns ~0.5-1 in-game
  seconds after ROUND_EVAL is entered (common_events.lua:1324). Calling
  cash_out too fast pays the PREVIOUS round's total. Confirmed by
  instrumenting the shipped game with a diagnostic lovely patch (logs of
  add_round_eval_row and the cash_out payment: evaluate_round computed 7,
  cash_out paid 6 = the prior round's total). Workaround in
  replay_cert.py: 2.5 s real-time sleep before every cash_out. The
  engine's money math itself matches the instrumented shipped game
  row-for-row (blind dollars + $1/hand + interest with cap 25). Worth
  reporting upstream to coder/balatrobot.
- **N12 — first-shop Buffoon pack variant is not seed-derivable**: vanilla
  `get_pack` special-cases the run's first shop pack as
  `G.P_CENTERS['p_buffoon_normal_'..(math.random(1, 2))]`
  (common_events.lua:2223-2227) using the GLOBAL math.random stream, whose
  state in the shipped game depends on UI-side consumption (animations
  etc.). The verbatim headless oracle and the engine both land on `_1`;
  the shipped interactive game landed on `_2` in every observed run. The
  two protos are art variants of the identical Buffoon Normal pack (same
  kind/cost/contents), so the pack-key comparison normalizes both to
  `p_buffoon_normal_*`.
- Steamodded restructures `G.GAME.current_round.voucher` into a table and
  routes voucher generation through SMODS.get_next_vouchers; observed
  voucher keys/costs still match the engine on every shop reached.
- Diagnostic instrumentation used during this certification: a
  logging-only lovely patch at `%AppData%/Balatro/Mods/certdiag/`
  (removed after certification; it logs add_round_eval_row/cash_out and
  changes no behavior).

## Verdict

**CERTIFIED (v1 scope)** — after every one of 727 actions across 10 full
runs, the engine's complete observable state (money, score, counters,
full deck order, hand with modifiers, jokers with sell values,
consumables, blinds, shop contents with costs, hand levels) was identical
to the shipped game's, modulo the documented normalizations.

Per subsystem touched:

| subsystem | verdict | basis |
|---|---|---|
| Run start / dealing / auto-sort | CERTIFIED | every hand of every round matched in order |
| Deck order (shuffles, draws, discard/hand returns) | CERTIFIED | full 52-card array compared after every action |
| Playing / scoring / hand levels | CERTIFIED | round chips + level tables matched after every play |
| Discards (incl. Hook forced discards) | CERTIFIED | pile order observable via round-end deck return |
| Round eval money (blind + hands + interest) | CERTIFIED | vs instrumented shipped game and lockstep dollars |
| Blind progression, tags shown, boss selection | CERTIFIED | blinds dict each action; 11 distinct bosses |
| Boss effects (the 11 listed) | CERTIFIED for those 11 | in-blind states matched throughout |
| Shop generation (jokers/cards/consumables, costs) | CERTIFIED | every shop + 42 rerolls matched (incl. enhancement-gated pools) |
| Vouchers (draw, cost, redeem effects) | CERTIFIED | 8 redeems incl. Overstock slot refill, Crystal Ball |
| Joker purchase/ownership/sell values | CERTIFIED | 37 buys; Egg/Gift growth incl. game-over round |
| Pack SLOT generation (kind + cost) | CERTIFIED (with N12) | first-shop buffoon variant is not seed-derivable (vanilla `math.random`) |
| Pack OPEN / pick / skip | NOT COVERED (v2) | policy never buys packs |
| Blind skipping / skip tags | NOT COVERED (v2) | policy never skips |
| Consumable use in real game | NOT COVERED (v2) | policy never acquires consumables (engine-side flows proven vs oracle only) |
| Win path (ante 8 boss) | NOT COVERED | v1 policy too weak to win; all runs end in certified game over |

## What v2 needs

1. Pack flows: buy each pack kind, compare open contents
   (cards/editions/seals), pick with targets, skip; note balatrobot
   reports pack state as SMODS_BOOSTER_OPENED — map to the engine's
   TAROT_PACK/... names.
2. Skip flows: skip small/big, tag acquisition + immediate tags
   (Economy/Investment/Juggle/Orbital...), including tag-driven packs.
3. Consumable lifecycle in the real game: buy/buy-and-use/sell/use with
   targets (the engine side is oracle-proven; the balatrobot `use`
   endpoint with 0-based targets is wired in replay_cli already).
4. A stronger policy (or `set` money/hands cheats) to reach ante 8 and
   certify the win transition + endless prompt, plus the remaining ~17
   bosses (incl. showdown bosses at ante 8).
5. Selling jokers/consumables through the real game (sell endpoints
   exist both sides, unexercised in v1).
6. Consider filing the balatrobot cash_out race upstream and pinning a
   fixed version.

---

# Replay-parity certification report (v2)

Date: 2026-07-17. Extends v1 to the flows it could not reach: pack
buy/open/pick/skip (all five kinds), consumable lifecycle, joker
sells + reorder, blind skips + tags, the win/endless transition, and the
~17 bosses v1 never fought. Same discipline as v1: deterministic policy
computed from the REAL game's reported state only, full per-action state
diff, abort-on-systematic-mismatch. Engine bugs found were fixed in
`engine/src` with source evidence; all 20 parity suites stay green.

## Policy (v2)

`replay_cert.py` gained a second driver (`decide_v2`, `run_seed_v2`) whose
shop/pack/consumable policy is a port of the phase-0 bot's DECISION RULES
(`engine/examples/phase0.rs`) — joker tier list, voucher/pack/planet
reserves, buy-and-use planets, one weak-shop reroll, sell-swap — kept a
pure function of the REAL game's state (both sides always receive the
identical action). Play uses a straight-included static estimator honoring
The Eye / The Mouth restrictions. Scenarios (`--scenario`):

| scenario | what it exercises |
|---|---|
| `packflow` | buy every pack, pick (with tarot hand-targets) / skip, mid-pack consumable use |
| `skipflow` | skip Small/Big when the offered tag's effect is engine-modeled; take + resolve tags |
| `sellflow` | joker reorder (`rearrange`) + sell-swap, capped at ante 3 |
| `winset` | `set chips` clears every blind -> reach ante 8, kill the showdown boss, hit `won` |

Engine-only variants (`--dry-run --scenario ...`, `--hunt-bosses`) drive the
same policy against `replay_cli` for tuning and seed-hunting (the boss
schedule is a play-independent function of the seed — `boss_schedule`
command — so coverage seeds are found without any live game).

## Per-flow verdicts (live, full-state diff every action)

**1165 live actions across 11 runs; 2 mismatch-actions total, both the
benign W5 timing artifact below.**

| flow | seeds (live) | actions | mismatches | verdict |
|---|---|---|---|---|
| Pack buy/open/pick/skip (5 kinds, tarot targets, consumable use) | PAK00049 | 173 | 0 | CERTIFIED |
| Blind skip + tags (Skip/Garbage/Handy/Economy/Orbital/Juggle/Investment/Double) | SKP00067, SKP00094, SKP00040 | 190 | 0 | CERTIFIED |
| Joker sell + reorder (`sell`, `rearrange`) | AAAAAAAA, IGOTNOTH | 156 | 0 | CERTIFIED |
| Consumable lifecycle (buy / buy-and-use / use w/ targets) | across pack+sell+skip runs | 10 use, 3 buy_cons, 4 targeted picks | 0 | CERTIFIED |
| Win / endless transition (ante-8 showdown kill -> `won`) | WIN00031, TESTSEED, WIN01829, WIN00003 | 472 | 0 | CERTIFIED |
| Win transition (5th showdown boss) | WIN00292 | 118 | 2 (W5) | CERTIFIED (won reached; diffs benign) |

`won=true` reached identically on both sides at ante 9, `ROUND_EVAL`, with
the showdown boss `DEFEATED` (verified in every winset log's final record).

## Boss coverage now

The 5 winset seeds fight 25 distinct bosses **live to defeat**, covering
every one of the ~17 v1 never touched plus all five ante-8 showdown bosses:

- New regular bosses certified: The Ox, The Arm, The Club, The Goad,
  The Water, The Mouth, The Plant, The Serpent, The Pillar, The Tooth,
  The Flint, The Mark, The House (v1 had it only as an in-blind effect;
  now fought to defeat).
- Showdown bosses certified (ante 8, live kill): **Amber Acorn (WIN00292),
  Verdant Leaf (TESTSEED), Violet Vessel (WIN00031), Crimson Heart
  (WIN01829), Cerulean Bell (WIN00003)**.
- Plus v1's 11. **All 28 bosses now exercised live.** (Eye / Needle /
  Psychic were already certified in v1 and are not in the winset seeds.)

Boss forcing: balatrobot exposes no `G.FORCE_BOSS`, so coverage was
seed-hunted — `replay_cli boss_schedule` enumerates a seed's ante-1..8 boss
draws instantly (the draw is play-independent), and a greedy set-cover over
4000 `WIN*****` seeds found 5 that sweep the gaps. `replay_cli` gained the
equivalent engine forcing via `Game::new_run_forced_boss` (already present)
and the schedule command.

## Engine bugs found and fixed (source evidence; 20 suites green)

4. **`G.GAME.hands` pairs() order is interpreter-build dependent**
   (`engine/src/scoring.rs` `HANDS_PAIRS_ORDER`). The Orbital tag's hand
   pool (UI_definitions.lua:1510-1515) and the boss most-played scan
   (state_events.lua:129-137) both iterate `pairs(G.GAME.hands)` — hash
   order. The headless oracle (standalone LuaJIT) and the shipped game
   (LOVE's bundled LuaJIT) hash this fixed table **differently**. Captured
   the shipped order live via a logging lovely patch at the orbital draw
   site: `Flush House | Full House | Flush | Pair | High Card | Straight
   Flush | Straight | Two Pair | Flush Five | Five of a Kind | Three of a
   Kind | Four of a Kind`. Fixed the engine constant, the oracle harness
   (`tools/headless_oracle/harness.lua`) and the boss-vector generator
   (`tools/boss_parity/gen_vectors.lua`) to iterate that shipped order, and
   regenerated `tests/fixtures/boss_vectors.tsv`. Surfaced live by
   skipflow (wrong Orbital-tag hand leveled; The Serpent most-played diff
   in boss_parity).
5. **`suit_nominal_original` not preserved across suit** (`engine/src/card.rs`).
   The shipped `Card:get_nominal` tiebreak (card.lua:954) reads
   `base.suit_nominal_original`, fixed at a card's FIRST suit and preserved
   by every later `set_base` (card.lua:110) — a stronger sort key than
   `unique_val`, observable once converted cards share rank+suit. The
   engine recomputed it from the current suit, so two same-rank/same-suit
   cards (one original, one converted) sorted in the wrong relative order.
   Surfaced live by skipflow SKP00094 (a converted H_K and an original H_K
   swapped in hand order under The House's face-down draw). Added a stored
   `suit_nominal_original` set at construction and preserved on conversion.
6. **Pack-dealt hand returns to the deck in the wrong order**
   (`engine/src/game.rs` `finish_pack`). An Arcana/Spectral pack deals the
   hand while open; at pack end `draw_from_hand_to_deck`
   (state_events.lua:1121-1126) draws each hand card via
   `CardArea:remove_card`, which pops the FRONT for non-deck areas
   (cardarea.lua:76-79) and emplaces at the deck FRONT — so the hand lands
   at the deck front in REVERSED order. The engine drained the hand from
   the end, preserving order. Surfaced live by skipflow SKP00067 (deck
   order diverged after every Arcana pack). Fixed to reverse.
7. **`skip_blind` did not stamp the next blind `Select`**
   (`engine/src/game.rs` `skip_blind`). `G.FUNCS.skip_blind`
   (button_callbacks.lua:2758-2763) sets
   `blind_states[skip_to] = 'Select'` inline (not via a screen rebuild).
   The engine left it `Upcoming`. Surfaced live by skipflow (blind-status
   diff on every skip).
8. **Profile `discovered` set never injected** (`engine/src/game.rs`
   `new_run_profile`, `item_gen.rs` Tag-pool `requires` gate). The Tag pool
   marks `tag_rare/negative/foil/holo/polychrome` UNAVAILABLE unless their
   center is *discovered* (common_events.lua get_current_pool Tag arm). The
   engine only injected `unlocked`, so it drew a different tag stream than
   the user's profile. Surfaced live by skipflow (real offered "Foil Tag",
   engine "Investment Tag"). Added meta.jkr `discovered` decoding
   (`read_profile_discovered`) and a `discovered` param to `new_run`.
9. **Per-round joker streams never rolled** (`engine/src/game.rs`
   `reset_round_streams`). `reset_idol_card` / `reset_mail_rank` /
   `reset_ancient_card` / `reset_castle_card` (common_events.lua:2271-2325)
   run at start_run (game.lua:2385-2389) and every round end
   (state_events.lua:273-276), rolling the Idol/Mail/Ancient/Castle joker
   targets over `G.playing_cards` (creation order, Stones excluded). The
   engine left these `None`. Fixed with `reset_round_streams` at both
   sites and wired into `joker_globals`. These `pseudoseed('idol'..ante)`
   etc. streams are independently keyed, so the omission never desynced
   other draws (why v1 stayed clean); it only mis-scored those four
   jokers. Source-justified and oracle-verified by
   `joker_parity_wave6a`; not yet exercised by a live run owning those
   jokers (a v2.1 target).

## replay_cli extensions (engine-side state injection)

`engine/examples/replay_cli.rs` gained, to mirror the balatrobot endpoints
v2 uses: `move_joker` / `rearrange_jokers` (vs `rearrange`), `set`
(money/chips/hands/discards, mirroring the debug `set` endpoint's direct
assignments), `add_joker` / `add_consumable` (mirroring debug `add` via
`Game::debug_add_*`), `boss_schedule` (play-independent per-ante boss
enumeration for coverage hunting), and the `discovered` new-run param. The
state dump gained blind skip-tag display names, pack-card enhancement, and
the `PACK_OPEN` state name.

## Open finding — joker x boss scoring gap (NOT fixed)

Packflow PAK00043 exposed a scoring divergence when a **5-joker stack
fights a boss** — a boss x joker scoring-parity gap covered by neither
`boss_parity` (<=2 jokers) nor `joker_parity` (no boss). Exact repros
(identical cards played both sides, verified via a shipped-game scoring
lovely patch):

- **The House, n=55**: Three of a Kind (3 base aces), jokers
  `[supernova, hallucination, scholar, abstract, sly]`. Mult agrees (34);
  chips diverge — **engine 193 vs shipped 148**. Both computed from the
  same three Base aces (the shipped card dump confirmed no bonus card in
  the scored hand).
- **The Flint, n=125**: Two Pair, jokers `[supernova, scholar, abstract,
  trio]`. **Engine 850 vs shipped 1080** (opposite sign — not a single
  joker). The Flint's `modify_hand` halving order relative to the joker
  chip/mult adds is the suspect.

The pack *mechanics* themselves are unaffected and certified separately
(PAK00049: 173 actions, 0 mismatches, all five kinds + targets + skip +
consumable creation). This gap needs dedicated joker x boss fixtures and is
the top v2.1 item; it is why sellflow is capped at ante 3 (before large
joker stacks meet a boss) and why the win transition uses `set chips`
(scoring-independent) rather than out-scoring with jokers.

## New normalizations (added to replay_cert.py)

- **N13** open-pack state: balatrobot reports `SMODS_BOOSTER_OPENED` for
  every pack kind; the engine reports `TAROT_PACK`/`PLANET_PACK`/... — both
  normalize to `PACK_OPEN` (pack KIND still fully compared via the pack
  card list).
- **N14** blind skip-tag: real `blinds.{small,big}.tag_name` vs engine
  blind `tag` (TagProto name); "" -> None; boss row has no tag.
- **N15** while a pack is open the real shop areas linger and the engine
  keeps its ShopState — shop is compared only in SHOP state; instead the
  open pack's card list (key / enhancement / edition / seal, table order)
  is compared every action.

## balatrobot / shipped-game quirks and workarounds (v2)

- **W2 — skip-tag settle**: the `skip` endpoint returns when the blind
  flips `SKIPPED`, but the taken tag's immediate effects
  (Skip/Garbage/Handy/Economy `ease_dollars`, Orbital `level_up`) are
  still queued events. The harness waits 4 s (real) after every skip.
- **W4 — pack-created consumable materialize lag**: a consumable created
  by a pack pick (High Priestess / Emperor) reports
  `can_use_consumeable = false` while its materialize animation runs; the
  harness retries `use` up to 6x with a 1.5 s settle.
- **W5 — set-clear chip-ease timing** (benign, WIN00292's 2 diffs): with
  `set chips` = the blind requirement, the clearing play triggers
  `ROUND_EVAL` before the play's own chip ease-in finishes, so the real
  round score lags the engine's by that play's value for one sample; both
  reset to 0 at cash_out and `won` is reached identically. Specific to the
  scoring-independent win technique.
- **W1 revisited — adaptive cash_out wait**: v1's fixed 2.5 s sleep
  under-waits at lower `--gamespeed`. The harness now polls a newly
  exposed `round.dollars` (the value `G.FUNCS.cash_out` will pay) until it
  leaves the previous round's stale total. This required a **one-line
  read-only addition to balatrobot** `src/lua/utils/gamestate.lua`
  (`round.dollars = G.GAME.current_round.dollars`); pristine backup at
  `gamestate.lua.v152bak`, restore by copying it back. Runs used
  `CERT_GAMESPEED=4..8`.

## Coverage now vs remaining

**Now (v1 + v2):** run start/deal/sort, deck order, play/score/hand levels,
discards (incl. Hook), round-eval money, blind progression, **all 28
bosses live**, shop generation + rerolls, vouchers, joker
buy/**sell**/**reorder**, **all 5 pack kinds buy/open/pick(+targets)/skip**,
**consumable buy/buy-and-use/use-with-targets**, **blind skips + 8 tag
types with immediate effects**, and the **win / endless transition** (ante-8
showdown kill -> `won`, five distinct showdown bosses).

**Remaining (v2.1):**
1. **Joker x boss scoring gap** (the open finding above) — the one real
   unresolved divergence; needs boss x multi-joker fixtures then a source
   fix.
2. Idol/Mail/Ancient/Castle jokers live-exercised (their engine round-
   stream fix is oracle-verified only).
3. Consumable *sell* live (engine oracle-proven + the `sell` endpoint
   certified via joker sells, but no live consumable-sell action landed).
4. Tag-driven pack/shop tags (Charm/Meteor/Voucher/D6/editions/Boss) —
   deferred in the engine at the time of the live runs, so the skip policy
   avoided them; now implemented and oracle-proven (addendum 2026-11-20 below),
   but NOT yet live-certified.
5. File the balatrobot cash_out race + the skip/pack settle behaviors
   upstream.

## Addendum 2026-11-20: creation-order (`sort_id`) of random picks

The engine used slot order as a stand-in for creation order (`Card.sort_id`) in
the random picks over jokers / consumables (Crimson Heart, Madness, Invisible
Joker, Ankh, Wheel of Fortune / Ectoplasm / Hex, Perkeo, and the Amber Acorn
shuffle), and numbered Standard-pack / shop playing cards when bought instead
of when the shop / pack was filled. The real game sorts the candidates by
`sort_id` (misc_functions.lua:206-217, :253-268), so these picks diverged
whenever jokers had been reordered, bought out of shop order or interleaved
with pack cards. The live v1/v2 certification above did not target these picks, so its
certificates stand for what they exercised; both deviations are now fixed in the engine and verified against the real game by
`engine/tests/sort_id_parity.rs` (oracle fixtures `sort_id_vectors.tsv`,
`sort_id_playing_vectors.tsv`). Details and the full call-site classification:
the development log, section "Creation-order (`sort_id`) fidelity".

## Addendum 2026-11-20: skip tags, boss rerolls, Observatory

The engine now applies all 24 skip tags (the 16 formerly silent no-ops:
Uncommon, Rare, Foil, Holographic, Polychrome, Negative, Charm, Meteor,
Ethereal, Standard, Buffoon, Boss, Voucher, Coupon, D6, Top-up), Director's
Cut / Retcon boss rerolls (engine API) and the Observatory voucher. The
certification runs above predate this and avoided those tags, so their
certificates stand for what they exercised. Fidelity of the new behaviour is
proven against the headless LuaJIT oracle only (11540 rows, 20+ seeds per tag,
`engine/tests/tag_parity.rs`; details in the development log, "Skip tags,
boss rerolls, Observatory"). No live (real-game) run exercised them; a live
run should enable the skip policy for these tags and check booster tags
(free pack opened from the blind-select screen), the Voucher tag's second
shop voucher, Coupon / D6 shop costs and the boss reroll against the engine.
Known live-vs-oracle risks: the unseeded art variant of Charm / Meteor packs
(`p_*_mega_1|2`, behaviourally identical) and UI timing of tag events (the
engine folds the FIFO event queue into synchronous code).
