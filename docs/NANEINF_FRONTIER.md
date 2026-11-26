# The naneinf frontier (CPU study, 2026-11-20)

Question: in the exact simulation, what does it take for one hand to overflow a
double (score >= 1.8e308, which the game prints as `naneinf`), how far from that
are ordinary winning boards, and how far is the cheapest engine from anything the
shop economy can supply? Strictly a CEILING / DISTANCE study: no number here is a
teacher signal, and nothing here sees hidden information (boards are constructed
directly, the exact luck-free preview scores them).

Everything is reproducible on CPU (no GPU, at most 4 threads were used):

| what | command (from `engine/`) |
|---|---|
| engine library + one-piece ablations | `cargo run --release --example frontier -- engines` |
| requirement ladder by ante | `... -- ladder` |
| annealer, all budgets (about 40 s each) | `... -- search --secs 40 --threads 4` |
| one budget / ban jokers (force another mechanism); `--budget` may repeat and matches by prefix; R rows are `B2r`, `B4r`, `B5xr2/4/8`, `B6r` | `... -- search --budget B2-strong --ban j_triboulet --label noTrib` |
| ablate annealer champions | `... -- explain <search output file>` |
| reachability Monte Carlo | `... -- reach --seeds 1500 --threads 4` |
| agent standing | `... -- agent [path to endless100.log]` |
| boards for the LuaJIT oracle | `... -- specs [search output files]` (library boards, then every `spec:` line of the files; append the rows you want checked to `../tools/frontier/boards.txt`) |
| oracle + compare | `cd tools/headless_oracle; BALATRO_SRC=<vendor/balatro_src/> luajit ../frontier/gen_vectors.lua ../frontier/boards.txt > ../../engine/tests/fixtures/frontier_vectors.tsv`, then `cargo test --release --test frontier_parity` (or `-- check <tsv>` for a row-by-row diff) |
| edge probe against the real game | `cd tools/headless_oracle; luajit ../frontier/edge_probe.lua` |

Code: `engine/src/frontier.rs` (board spec, builder, best-hand scorer),
`engine/examples/frontier.rs` + `engine/examples/frontier/{common,engines,search,reach}.rs`,
`tools/frontier/{gen_vectors,gen_blind_ladder,edge_probe}.lua`,
`engine/tests/{frontier_parity,blind_ladder,swashbuckler_edition,frontier_edge}.rs`,
`engine-py/tests/nonfinite.rs`.

## CORRECTION (2026-11-20, later the same day): the "unreachable" conclusion is wrong

**Do not quote the study's headline ("naneinf cannot be assembled within the 38 playable antes",
findings 3 and 5 below, section 5, section 7).** It holds only inside the study's own model. A check
against documented unmodded runs (web research; the community guide https://balatrowiki.org/w/Guide:_naneinf
plus three first-hand reports at antes 25-26 and a blog claim at ante 26) shows a mechanism the study
never modelled. Those sources are claims: no video or save for any of them, whether the forum and blog
runs were mod-free is not stated, so "humans have done it" is unverified. What follows is verified in
the simulation (Lua source, the engine, and the real game code under LuaJIT), not in the community.

**What the study capped.** Held cards: 7 in the hand-built engine E01 (hand of 8, play 1: 17.3 orders of
magnitude, 38.8 with Plasma); at most 12 cards in the annealer's abstract rows and 10 in the
constructible-slot R rows (section 4, "hands above 8 cards"); "Held-card Baron / Mime: never wins the
search". Hands per blind: not modelled (4). Cards created or drawn inside the round: not modelled
(only persistent counters such as Hologram). With 11 held Kings the best held-card board is
`11 x 20 x log10(1.5) = 38.7` orders (77 on Plasma), against the 154 (Plasma) / 308 (other decks) the
overflow needs: that is why the search "never found" it.

**The real mechanism (one final hand, built mid-round).**

* Per held King, with `B` Baron-type jokers (Baron plus its Blueprint / Brainstorm copies) and `M`
  Mime-type jokers: it triggers `1 + red seal + M` times (Mime and every copy of it add a retrigger,
  the red seal one; Mime's `cardarea == G.hand` branch, `card.lua:3386`, `state_events.lua:798-823`;
  Mime only fires when the card has an effect, which a steel King does), and every trigger multiplies
  the mult by 1.5 (steel, `common_events.lua:624-633`) and by 1.5 per Baron-type joker (Baron's
  `cardarea == G.hand` branch). So each held King contributes `1.5^((1+B)(2+M))`.
* Kings needed (mult >= 2.7e154 on Plasma, which balances chips and mult; product >= 1.8e308 on the
  other decks; a High Card at level 1, so hand levels are irrelevant):

| B | M | factors of 1.5 per King | orders per King | Kings, Plasma | Kings, other decks |
|---|---|---|---|---|---|
| 1 | 1 | 6 | 1.06 | 147 | 292 |
| 3 | 1 | 12 | 2.11 | 74 | 146 |
| 3 | 2 | 16 | 2.82 | 55 | 110 |
| 3 | 3 | 20 | 3.52 | **44** | **88** |

* Where the Kings come from, in one round and far past the hand size (the study's budgets had no such
  term). **Cryptid** puts two full copies of the selected card into `G.hand` per use (`card.lua:1201-1216`;
  `G.hand:emplace` has no limit check; seal and enhancement are copied): 7 Kings plus k Cryptids give
  7 + 2k (25 Cryptids from a Perkeo hoard reach the 57 of the forum report). **The Serpent** draws exactly
  3 cards after every play or discard whatever the hand size (`state_events.lua:363-368`), and **Burglar**
  gives +3 hands and zeroes the discards at blind selection, once per Burglar-type joker: its branch
  (`card.lua:2522-2527`) has no `not context.blueprint`, so every Blueprint / Brainstorm copy adds +3
  (Burglar plus 4 copies: +15, 19 hands; the guide's 21 adds Grabber / Nacho Tong). Playing one card per
  hand grows the hand by 2 per play: `8 + 2 x 18 = 44` at the last of 19 hands, 48 with 21 hands.
* So the window: a final hand of about 45 held red-seal steel Kings under B = M = 3 on Plasma is a High Card
  that scores `inf`; the community puts the practical window after ante 24 and the common targets at
  antes 25-31. The ante-38 boss needs 9.0e288 (section 1.2), so the requirement is not what stops it.

**Engine and oracle on exactly this.** Every piece was run through `Game::play`, the exact preview and the
218 subset previews, and through the real game code under LuaJIT, bit for bit:

* 62 held-hand scoring rows (`tools/deep_parity/gen_scoring.lua` groups `held` and `held_plasma`,
  replayed by `engine/tests/deep_scoring_parity.rs`, now 502 scenarios): 1..89 held steel red-seal Kings
  under four Baron / Mime / Blueprint / Brainstorm layouts, (B, M) = (1, 1), (3, 1), (1, 2), (3, 3), on Red
  and Plasma; Shoot the Moon / Raised Fist / Blackboard beside Baron and Mime over 12 and 48 held cards;
  a Pair played over 44 held; a held pile that clears a blind; and **Cryptid-built piles** (the oracle USES
  `c_cryptid` 1, 2, 3, 6 and 12 times on a King, the engine does the same). Results: (3, 3) with 44 held
  Kings on Plasma scores `inf` (chips = mult = 4.56e154 after the balance) and the round clears; 89 Kings
  on Red is `inf`, 57 give mult 5.5e200; (1, 1) with 89 Kings only 1.1e94. All bit-equal; preview equals play.
  This path (held-in-hand effects over up to ~90 cards with 4-5 retriggers per card) was not exercised by
  any earlier fixture.
* The assembly route (`tools/deep_parity/gen_serpent.lua`, `engine/tests/serpent_burglar_parity.rs`, 45
  rows): a forced Serpent boss, a deck of red-seal steel Kings, Blueprint x3 + Burglar + Baron + Mime +
  Brainstorm: 19 hands and 0 discards at the boss select (5 Burglar triggers, copies included); the hand
  goes 8, 10, ... 36 (52-card deck, running dry) and 44 (82-card deck) with one card played per hand;
  hands, discards, hand size, deck size, chips and dollars equal after every play.
* No engine change was needed for any of it.

**What stays valid and what does not.**

| part of this document | status |
|---|---|
| section 1 (three fidelity defects, the edge at ante 38 / 39, parity artefacts, the 62 boards) | valid, bit-equal to the real game |
| section 2 (requirement ladder) | valid |
| section 3 engine library (E01-E12 as scoring facts) | valid as the scores of those boards; E01's 7 held cards is a choice, not a limit of the game |
| section 4 ceilings, "about 4x / 8x the widest resource class", finding 3 | **not valid as ceilings**: they bound the study's resource classes (hand <= 12, no in-round creation, 4 hands), not what the game allows. A held-card budget (held cards, triggers per card, hands per blind) is missing |
| section 5 reachability, finding 5, section 5.1 Perkeo estimate | **not valid as a conclusion**: the sighting statistics are valid data, but "nothing the shop economy supplies gets near it" ignores in-round duplication; the Perkeo estimate is in the right range but undercounts copiers (Perkeo plus 4 copiers = 5 consumable copies per shop exit) |
| section 6 (the agent's boards sit at 1e5-1e7) | valid; the distance statement in finding 4 is about resource classes the agent does not use |
| "Held-card Baron / Mime never wins the search" | an artefact of the 12-card cap; redoing the search with held-card budgets is open |

**The env cannot represent such a hand today** (`engine-py/tests/big_hand_env.rs` pins the facts; the
engine side is unlimited):

* observation: `MAX_HAND = 16` card rows; held cards 17.. are scored by the engine but invisible (only
  `G_HAND_COUNT = len / 16`, unclamped, sees them); a 44-card hand shows 16 rows;
* actions: the Rust API accepts play / discard / consumable-target indices below 16; the vec-env and the
  policy's action head play and discard through the 218 static subsets of the **first 8** slots
  (`engine-py/src/subsets.rs`, `policy.SUBSETS`), so cards 8.. can never be played or discarded by the
  trained policy. The `sub_play` preview rows (first-8 subsets) DO include every held card in the score
  (exact, tested at 8 / 44 / 57 / 90 held), so the policy would see the payoff of a play without seeing
  the pile;
* consumables: `MAX_CONS = 4` slots in the observation (a Perkeo hoard of Negative Cryptids hides all but
  4); joker slots 10 are enough (7-9 are needed);
* a naneinf hand would need from the env: (1) a summary of the held pile beyond the first 16 cards (counts
  of held steel / red-seal / King cards, or simply the previewed score of a 1-card play, which is already
  exact); (2) a pace feature that knows Burglar / Serpent / Cryptid (hands left times the draw rate);
  (3) episode length: antes 25-31 are 75-95 rounds with up to 19-21 hands per boss round; (4) the policy
  must be able to play ONE specific card repeatedly (it can: a size-1 subset of the first 8 slots) and to
  target Cryptid on a red-seal steel King (it can if the King sits in the first 16 slots; at most 3
  targets per use). Nothing here is trained or claimed: it is what the representation would have to carry.

## 0. Findings in one screen

1. **The simulation was NOT exact in the huge-number regime; three defects found and fixed**
   (each with an oracle proof, section 1): LuaJIT's `x^n` for integer `n` is repeated
   squaring, not libm `pow` (blind requirement off by ulps from ante 21); Lua's `%` is
   `a - floor(a/b)*b`, not fmod (same antes); the Observatory held-Planet count was a `u8`
   that wrapped at 256 (a 400-Planet hoard scored as 144). After the fixes the requirement
   ladder is bit-equal to the game to ante 60 and 62 constructed boards (up to and including
   overflow boards) are bit-equal to the real game code. (A fourth defect was in this study's
   own board constructor, not in the engine: it dropped joker editions from the sell value,
   which broke Swashbuckler boards; found by review, fixed and fixture-covered, section 1.3.)
2. **The edge of endless play is ante 38.** From ante 39 `get_blind_amount` is NaN
   (amount overflows, `inf - inf%inf`), `chips - blind >= 0` is false for every score
   including `inf`, and the run ends by game over at the last hand of the first NaN blind.
   An infinite score clears ante 38 (boss needs 9.0e288) and nothing after it.
   `number_format(inf)` really is the string `naneinf` (probed in the game code).
3. **(Not valid as ceilings, see the correction above.)** **Ceilings (strict: no duplicate jokers, Triboulet and friends allowed, luck-free).**
   Ante-8 resources reach 1e32 per hand, mid-game resources 5e47, "strong build"
   resources 5e94, and with constructible slots only (at most 8 jokers in total, hand 10, one
   legendary) 3e93; 8 slots / 12-card hands / 300 modified cards 5e149. The first abstract
   budget that overflows needs about 4x those (levels 2400, held Planets 600, scaler events
   6000); with constructible slots it is about 8x (levels 4800, Planets 1200, events 12000).
   Plain Plasma Deck alone doubles the exponent. Section 4.
4. **Winning boards are 25-30 orders of magnitude below the cheapest ceiling.** The stored
   endless results (mean final ante 9.87, max 12) imply round scores of 1e5 to 1e7; the
   ante-8-resource ceiling is 1e32; the exponent distance to naneinf is 300 (section 6).
5. **(WRONG outside the study model, see the correction above.)** **Nothing the shop economy supplies gets near it inside the 38 playable antes.** With
   hindsight, every pack opened and 4 free rerolls per shop, the expected-resource ceiling by
   ante 38 is 1e92 (up to 1e196 only if Perkeo is found, p = 0.16, early enough to hoard the 342-Planet maximum: an upper bound, section 5.1).
   Naneinf is a hoarding / scaling question, not a build-quality question (section 5).

## 1. Is the simulation exact in this regime? (task 1)

Method: every claim below is proved against the real game code running under LuaJIT
(`tools/headless_oracle`), not against a reading of the source.

### 1.1 Defects found and fixed (engine behaviour change = fidelity fix, golden fixtures unaffected)

| defect | where | effect | fix | proof |
|---|---|---|---|---|
| `x^n` is not libm `pow` for integer `n` | `game.rs get_blind_amount` | LuaJIT evaluates `x^n` (n integer-valued, fits int32) by repeated squaring: `10^49 = 1.0000000000000001e49`, `10^23 = 9.9999999999999992e22`; Rust `powf` differs in the last bits | `game::lua_pow` (square-and-multiply, else `powf`) | `tests/blind_ladder.rs` |
| Lua `a % b` is `a - floor(a/b)*b` | same | the game's `amount - amount % 10^k` keeps rounding noise (`2.1000000000000006e149`); Rust `%` (fmod) gives the clean value | `game::lua_mod` | same |
| Observatory held-Planet count was `[u8; 12]` | `JokerGlobals::observatory`, `Game::observatory_counts` | at 256 held Planets of one type the count wrapped (400 scored as 144; in debug builds it would panic) | `[u32; 12]` | `frontier_parity` (400, 342, 300, 2000-Planet rows) |

Before the fixes the first mismatching ante was 21 (scaling 1) / 22 (scalings 2, 3); all
antes <= 20 and every golden episode (max final ante 8 in both golden fixtures, no episode
holds 256 Planets) are unaffected, so `golden_digest*.tsv` stay byte-identical by
construction. The fixes change `get_blind_amount` only for antes >= 21 (a relative change of
at most 2e-15) and the Observatory count only above 255 Planets.

Not verifiable here: the shipped game's LuaJIT (2.1.0-beta3 bundled in LOVE) versus this
machine's LuaJIT 2.1.1753364724. The `powi` algorithm has been unchanged for years and
`lj_vm_mod` is `a - floor(a/b)*b` in both, but a one-ulp difference in a requirement above
2^53 cannot be checked without the shipped binary.

### 1.2 What the game does at the edge (oracle probe, `tools/frontier/edge_probe.lua`)

```
number_format(math.huge) = naneinf          number_format(0/0) = nan       number_format(1.7e308) = 1.700e308
inf - inf >= 0: false   inf - nan >= 0: false   1e300 - nan >= 0: false   inf - 1e289 >= 0: true
ante 38: blind.chips = 4.5e+288   one-hand score inf -> state ROUND_EVAL (cleared)
ante 39: blind.chips = nan        one-hand score inf -> state GAME_OVER (last hand)
```

* The requirement table is finite through ante 38 for scalings 1, 2 and 3 (Plasma x2 and
  Violet Vessel x6 also stay finite: 1.1e290 at scaling 3), then NaN for every ante >= 39.
  A NaN blind is unclearable: the round ends only by running out of hands.
* The engine reproduces this: `self.chips >= NaN` is false, so the same game over
  (`tests/blind_ladder.rs::infinite_score_clears_ante_38_but_not_the_nan_blind_of_ante_39`).
  The Lua test `chips - blind >= 0` and the Rust `chips >= blind` agree on every reachable pair
  (both `false` for NaN; `inf - inf` would differ but no blind is `inf`).
* Consequence for the "ante 39" intuition: naneinf (a hand >= 1.8e308) is a different thing
  from reaching ante 39. A score of 1e289 already clears ante 38 and an infinite score clears
  nothing past it. The ante-38 boss (x2) needs 9.0e288, only 19.8 orders of magnitude short of
  overflow: **clearing the last clearable boss and naneinf are the same exponent class.**
* The engine itself (score, chips, `play`, game over) is IEEE-faithful in every case probed
  above. The env layer was NOT finite there (review finding, fixed): with the default
  `score_coef = 0.0`, `0.0 * ln(1 + inf)` was a NaN reward on the blind-clear step; the loss
  term and the v3 observation `l2()` (`G_BLIND_CHIPS`, `G_CHIPS`, every `l2` field) passed
  `inf` / NaN straight through (`obs_v4` already clamped). Now (the numerics branch's representation, the only one in the tree; this paragraph described a
  first version with a 1e300 clamp): `l2` maps NaN to 0 and saturates at `f64::MAX` (inf reads 1024),
  `l2_req` / `lg16_req` saturate a NaN requirement HIGH, `ln1p_sat` feeds the score and loss terms,
  `PV_OVERFLOW` / `PV_REQ_NAN` / `PV_NAN_SCORE` flag the regime, an unclearable round earns no loss
  credit (the development log section 10.3-10.6, `engine-py/README.md` "Large numbers"). Test: `engine-py/tests/nonfinite.rs` (a real overflow
  board driven through the env at ante 38 and at the NaN blind of ante 39; fails on the old code
  with `reward NaN` and a non-finite `obs.global`). `HUMANLIKE_PLAN.md` H8 item 1 is covered for
  reward and observation; the GAE / value-target path never sees a non-finite number any more.

### 1.3 Parity artefacts added

* `tools/frontier/gen_blind_ladder.lua` -> `engine/tests/fixtures/blind_ladder_vectors.tsv`
  (3 scalings x ante 1..60, amount, x1, x1.5, x2, x6, game display string);
  `tests/blind_ladder.rs` requires bit equality.
* `tools/frontier/gen_vectors.lua` -> `engine/tests/fixtures/frontier_vectors.tsv`: 62 complete
  boards built in the REAL game (jokers with editions and scaling state, played and held
  cards with enhancement / edition / seal, a full deck for deck-derived jokers, hand levels,
  held Planets + Observatory, Plasma Deck, slots, Idol card) and played through the real
  `evaluate_play`. `tests/frontier_parity.rs` requires bit equality for BOTH the luck-free
  preview and the real `Game::play` on a clone: **62 / 62 equal**, 8 of them overflow rows
  (`inf` on both sides); it also asserts that every fixture row is checked and that a
  Swashbuckler row with a joker edition is present.
  The set: all 15 engine-library boards (E01..E12; E08 re-generated with the capped Campfire),
  29 champions of the first search (every budget, the no-Triboulet / no-face-x / no-Perkeo
  variants, the Perkeo hoards, 12 jokers with duplicates), 5 Swashbuckler boards with joker
  editions (`sw1..sw5`, see the defect below) and 13 champions of the re-run search (abstract
  budgets, the R rows, overflow rows; names end in `.v2`).
  Examples (engine = oracle, exactly): E02 3.356534e27, B2-strong 4.168896e95,
  B5-wide 2.572195e155, B4d (12 jokers, duplicates) 1.014348e194, plasma_baron_mime 6.956360e38,
  observatory_400 4.371431e71, observatory_overflow `inf`.
* **Defect found in the first version of this study by review (fixed): joker editions in sell
  value.** `Board::apply` built `JokerMeta` with `edition: None`, so `joker_sell_value` ignored
  a joker's purchase edition and Swashbuckler (mult = sum of the OTHER jokers' sell values)
  scored low: `j_swashbuckler + j_joker@polychrome`, S_A played: real game 192, engine 144
  (with `@negative`: 128 vs 96). The 44-row fixture contained no Swashbuckler board, so
  44 / 44 passed; a random cross-check of 40 boards found 3 DIFFs, all Swashbuckler with an
  edition on another joker. The engine's real shop path (`add_joker_from_gencard`) always
  stored the edition; only the frontier board constructor lost it, so no `Game::play`
  behaviour changes. Fix: `Board::apply` converts the joker's edition into `JokerMeta.edition`.
  Proof: oracle rows `sw1..sw5` (foil / holo / polychrome / negative, an Egg, a Plasma
  Triboulet + Baron + Mime stack) in `frontier_vectors.tsv` and
  `tests/swashbuckler_edition.rs`; the old code fails both with `144 vs 192`.
* Oracle-side pitfalls found while building it (so the next person does not repeat them):
  `D.new_run` keeps the previous `viewed_back`, so a Plasma board leaks into every later
  board unless the deck is passed every time; planet centers must be read from
  `G.P_CENTERS` (Jupiter is Flush, Saturn is Straight); crafted cards are not in
  `G.playing_cards` unless inserted (deck tallies); `pump` needs a larger frame cap for
  thousands of consumable cards.

## 2. Requirement ladder (task 2)

log10 of the chips a blind needs. Small = `amount`, Big = 1.5x, Boss = 2x (Violet Vessel
6x, Wall 4x, Needle 1x, Plasma Deck doubles everything). Clearing a blind needs the ROUND
score (sum of the hands played) to reach it: with N equal hands, subtract log10(N) (-0.6
for 4 hands); a last-hand-only engine (Dusk) must carry the whole requirement in one hand.

| ante | scaling 1: Small | Boss x2 | Violet x6 | scaling 2: Boss x2 | scaling 3: Boss x2 |
|---|---|---|---|---|---|
| 1 | 2.48 | 2.78 | 3.26 | 2.78 | 2.78 |
| 2 | 2.90 | 3.20 | 3.68 | 3.26 | 3.30 |
| 3 | 3.30 | 3.60 | 4.08 | 3.72 | 3.81 |
| 4 | 3.70 | 4.00 | 4.48 | 4.20 | 4.26 |
| 5 | 4.04 | 4.34 | 4.82 | 4.60 | 4.70 |
| 6 | 4.30 | 4.60 | 5.08 | 4.86 | 5.08 |
| 7 | 4.54 | 4.85 | 5.32 | 5.08 | 5.34 |
| 8 | 4.70 | 5.00 | 5.48 | 5.30 | 5.60 |
| 9 | 5.04 | 5.34 | 5.82 | 5.66 | 5.96 |
| 10 | 5.75 | 6.05 | 6.53 | 6.34 | 6.64 |
| 11 | 6.86 | 7.16 | 7.64 | 7.45 | 7.76 |
| 12 | 8.48 | 8.78 | 9.26 | 9.08 | 9.38 |
| 13 | 10.67 | 10.97 | 11.45 | 11.27 | 11.56 |
| 14 | 13.46 | 13.76 | 14.24 | 14.06 | 14.34 |
| 15 | 16.89 | 17.19 | 17.66 | 17.48 | 17.78 |
| 16 | 20.93 | 21.24 | 21.71 | 21.53 | 21.83 |
| 17 | 25.62 | 25.92 | 26.40 | 26.23 | 26.51 |
| 18 | 30.96 | 31.26 | 31.74 | 31.56 | 31.87 |
| 19 | 36.96 | 37.26 | 37.74 | 37.56 | 37.87 |
| 20 | 43.63 | 43.93 | 44.41 | 44.24 | 44.53 |
| 22 | 59.00 | 59.30 | 59.78 | 59.62 | 59.92 |
| 24 | 77.20 | 77.51 | 77.98 | 77.82 | 78.12 |
| 26 | 98.28 | 98.58 | 99.06 | 98.89 | 99.19 |
| 28 | 122.30 | 122.60 | 123.08 | 122.90 | 123.21 |
| 30 | 149.32 | 149.62 | 150.10 | 149.93 | 150.24 |
| 32 | 179.43 | 179.73 | 180.21 | 180.03 | 180.30 |
| 34 | 212.64 | 212.94 | 213.42 | 213.25 | 213.53 |
| 36 | 249.04 | 249.34 | 249.82 | 249.64 | 249.94 |
| 38 | 288.65 | 288.95 | 289.43 | 289.26 | 289.56 |
| **39+** | NaN | NaN | NaN | NaN | NaN |

(every ante 1..40 is printed by `-- ladder`; the last finite ante is 38 for all three
scalings). The ladder is roughly quadratic in log: +6 per ante around ante 18, +10 around
ante 26, +20 around ante 38.

## 3. Known engines, constructed and ablated (task 1)

Sources (web research, generic queries only; community claims are anecdotal and were used
only to decide WHICH boards to construct, every number below comes from the simulator):
the Baron + Mime guides ([games.gg](https://games.gg/balatro/guides/baron-mime-balatro-build/)),
the "naneinf" explainer
([Balatro University summary](https://setsideb.com/?p=9384)),
a community naneinf calculator ([nickgcioffi.github.io/naneinf-calc](https://nickgcioffi.github.io/naneinf-calc/)),
and player reports on Perkeo + Observatory + negative Planets, Plasma Deck and Perkeo +
Cryptid ([dood.gg Observatory page](https://dood.gg/en/balatro/vouchers/%E5%A4%A9%E6%96%87%E5%8F%B0),
Steam discussion threads surfaced by the same queries). The reports agree on the families:
held-card engines (Baron + Mime + steel red-seal Kings, Blueprint / Brainstorm copies), Plasma
Deck squaring, Perkeo hoarding Observatory Planets, retrigger stacks.

All boards: 8 held+played cards (the hand), Red Deck unless noted, Small Blind, no boss
effect, hands_left 4 unless noted, luck-free (Lucky/Bloodstone only when certain), best of
every card-multiset play. Slot order is brute-forced over every permutation; the order
shown is the best one. "-x" = log10 of the best score with that piece removed (one at a
time; rows of <= 6 jokers re-optimise the order). Duplicate jokers appear only where stated
(Ring Master / Showman buys them, then it is sold).

| id | engine (exact construction) | log10 score | carried by (log10 without) |
|---|---|---|---|
| E01 | jokers `Mime, Baron, Brainstorm, Blueprint, Steel Joker` (best order: see `-- engines`); hand = 8 x K-hearts steel red-seal, play 1 (7 held), deck = 52 of them (Steel Joker counts steel in the whole deck) | **17.25** | Baron 8.6, Mime 12.3, Blueprint 13.6, Brainstorm 13.6, Steel Joker 16.2, steel 11.3, red seals 13.3 |
| E01b | same with real duplicates (Baron x2, Mime x2, Ring Master) | 16.19 | Baron 11.3, Mime 12.5, steel 11.3, red seals 12.3 |
| E11 | E01 on the **Plasma Deck** | **38.84** | Plasma removed 21.12 (log doubles) |
| E02 | Triboulet + Brainstorm + Blueprint + Sock and Buskin + Hanging Chad; 8 x K-hearts glass / polychrome / red seal, play 5 = Flush Five (levels 1) | **27.53** | Triboulet 16.7, glass 20.9, polychrome 23.7, red seals 22.1, Brainstorm/Blueprint 22.1, Sock 20.2, Chad 25.3 |
| E03 | Photograph + Hanging Chad + Sock + Blueprint + Brainstorm, same cards | 18.83 | glass 10.7, polychrome 14.1, Sock 14.0 |
| E04 | The Idol (idol card = the deck's one card) + same stack, 5 x Q-diamonds | 27.53 (= E02: Idol and Triboulet are both x2 per trigger) | as E02 |
| E05 | Dusk + Seltzer + Hack + Sock + Chad, last hand, same cards; no x-joker at all | 16.72 | glass 8.6, polychrome 12.0, Hack 16.7 (unused), each retrigger 14.3 |
| E06a/b/c | Perkeo + Observatory + P held matching Planets (P = 20 / 100 / 400), play 1 card | 4.73 / 18.81 / **71.64** | Observatory x1.5 per Planet: log10 = 0.176 P |
| E07 | Bloodstone + Oops! All 6s (probability 2/2: certain) + Blueprint + Brainstorm + Sock on Hearts | 20.35 | Oops 15.7 (Bloodstone becomes certain) |
| E08 | five scalers: Hologram x26 (100 cards created), Campfire x16 (60 sells since the last boss; it resets at every boss, so this is the in-ante cap; the first version banked x26 = 100 sells, which no run can carry into a hand), Constellation x26 (250 Planets used), Canio x26 (25 face cards destroyed), Glass Joker x26 (33 glass broken) | 10.39 | scaling state removed 3.5; Campfire alone 9.19 |
| E10 | Joker Stencil alone, negative, 8 slots | 2.16 | the weakest "x-joker" |
| E12 | Perkeo + Observatory + 2000 Planets | **OVERFLOW (naneinf)** | 1.5^2000 = 1e352 |

Mechanism summary (identical in every strong board the annealer finds, section 4):

* every scoring-card trigger multiplies the mult by `x2 (Triboulet or Idol, per K/Q or the
  idol card) x2 (glass) x1.5 (polychrome)` and retriggers ADD: red seal +1, Sock and Buskin +1
  on faces, Hanging Chad +2 on the first card, Seltzer +1, Dusk +1 on the last hand, Hack +1,
  Mime +1 per held card; Blueprint and Brainstorm copy the x-joker AND each retrigger, so a
  copy is worth one exponent step, not a factor. 5 scoring Kings x ~9 triggers x log10(x2
  x2 x1.5 x2 ...) = 25-30.
* held cards: steel x1.5 and Baron x1.5 per held King per trigger, Mime/red seal add triggers
  (7 held cards, 3-4 triggers): 17-21 without Plasma.
* Plasma Deck: score = ((chips + mult)/2)^2 => log10 doubles (-0.6): the single largest lever
  in every budget that allows it (drop 44 of 95 at B2, 72 of 150 at B5).
* held Planets under Observatory: +0.176 per Planet, linear in a hoard (needs Perkeo).
* additive things (hand levels, planets that level, joker chips) are worth 1-3 log10 at any
  budget: hand levels are NOT a naneinf lever (level 2400 of one hand = +4.5).

## 4. Frontier search: ceiling table (task 3)

Optimiser: simulated annealing (geometric cooling 3.0 -> 0.03 log10, 6000 steps per
restart, restarts until the deadline) over a discrete board: joker row (150-joker catalogue
minus Obelisk, edition, scaler events), hand of H cards (rank, suit, enhancement, edition,
seal), copies of one card in the deck, hand levels per hand type, held Planets per hand type,
Observatory, Plasma, last-hand flag. Objective: log10(chips x mult) of the best play (every
card-multiset subset) from the engine's exact luck-free preview. 4 independent annealers per
budget, 40 s each (about 0.2-2 million evaluations per budget, fewer for 12-card hands);
the table is the best of 4, the spread is shown. **These are lower bounds on the true
ceiling** (annealing finds feasible boards, it does not prove optimality; large budgets are
visibly under-converged, +-10 between runs).

Constraints (the "cost" of a board): total hand+deck modifications (enhancement, edition and
seal each count 1), duplicated (rank, suit) cards (Cryptid / DNA / Death), banked scaler
events (Yorick counts 23 per +1 because it needs 23 discards; Madness is excluded because it
destroys a joker per event; **the two TRANSIENT scalers are capped at what one scoring hand
can carry: Hit the Road resets to x1 every round, so at most 25 events (5 Jacks per discard,
5 discards), Campfire resets at every boss, so at most 60 sells since the last boss**; every
other scaler in the catalogue keeps its value for the whole run), jokers with an edition
(negative adds a slot), total hand levels, held Planets (more than 6 requires Perkeo in the
row), Observatory and Plasma allowed or not, and **no duplicate jokers** unless the budget says
`+dupJ`.

Two kinds of rows. The **abstract resource classes** (B0..B6, Bnat, +dupJ) count `slots` as the
number of non-negative slots and add up to 4 negatives on top (B2 can field 9 jokers, B4/B5 up
to 12), hand size up to 12 and legendaries for free: they measure how big a RESOURCE class
must be, not what a run can build. The **R rows** (`B2r`, `B4r`, `B5xr*`, `B6r`, review
finding 4) are the constructible-slot version: 5 base slots (Antimatter or the Black Deck
cannot be combined with the Plasma Deck every champion uses), **at most 8 jokers in total
including negatives**, hand size at most 10 (base 8 + Paint Brush + Palette vouchers), **at
most ONE legendary joker in the row** (one Soul), the same countable resources as the
abstract class they follow. The R rows also keep the transient caps.

Results (4 independent annealers per budget, 40 s each, 4 threads; re-run after the transient
caps and the R rows were added; `-- search --secs 40 --threads 4`):

| budget | slots | hand | mods | dup cards | levels | Planets | joker editions | scaler events | best L | runs (4) | clears boss of ante (Plasma x2 applied) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-ante8 | 5 | 8 | 6 | 2 | 20 | 0 | 2 | 20 | **32.1** | 32.1, 32.1, 30.6, 30.2 | 18 (no Plasma) |
| B1-mid | 5 | 8 | 15 | 6 | 40 | 4 | 3 | 60 | **47.7** | 47.7, 47.4, 46.5, 45.5 | 20 (no Plasma) |
| B2-strong | 5 | 9 | 30 | 15 | 80 | 12 | 4 | 150 | **94.7** | 94.7, 93.0, 90.4, 90.0 | 25 |
| B3-neg6 | 6 | 10 | 60 | 30 | 150 | 30 | 5 | 300 | **101.0** | 101.0, 99.1, 98.7, 98.4 | 26 |
| B4-neg8 | 8 | 10 | 120 | 60 | 300 | 60 | 8 | 600 | **118.7** | 118.7, 109.8, 109.7, 109.4 | 27 |
| B5-wide | 8 | 12 | 300 | 100 | 600 | 150 | 8 | 1500 | **149.7** | 149.7, 149.4, 144.0, 143.5 | 29 |
| B5x2 | 8 | 12 | 600 | 200 | 1200 | 300 | 8 | 3000 | **210.3** | 210.3, 202.8, 185.1, 182.4 | 33 |
| B5x4 | 8 | 12 | 600 | 200 | 2400 | 600 | 8 | 6000 | **OVERFLOW** (1 of 4; others 287.4, 285.7, 284.0) | | 38 (and naneinf) |
| B5x8, B6-unbounded | 8 | 12 | 600 / 400 | 200 | 4800 / 2000 | 1200 / 1500 | 8 | 12000 / 10000 | **OVERFLOW** (4 of 4 each) | | 38 |
| B2d +dupJ | 5 | 9 | 30 | 15 | 80 | 12 | 4 | 150 | 127.5 | 127.5, 127.5, 127.4, 127.1 | 28 |
| B4d +dupJ | 8 | 10 | 120 | 60 | 300 | 60 | 8 | 600 | 194.1 | 194.1, 193.8, 193.5, 193.3 | 32 |
| B6d +dupJ | 8 | 12 | 400 | 200 | 2000 | 1500 | 8 | 10000 | OVERFLOW (4 of 4) | | 38 |
| **R rows** (<= 8 jokers in total, hand <= 10, one legendary) | | | | | | | | | | | |
| B2r-strong | 5 | 9 | 30 | 15 | 80 | 12 | 4 | 150 | **93.4** | 93.4, 92.8, 92.0, 89.7 | 25 |
| B4r-neg8 | 5 | 10 | 120 | 60 | 300 | 60 | 8 | 600 | **95.4** | 95.4, 93.0, 89.7, 89.7 | 25 |
| B5xr2 | 5 | 10 | 600 | 200 | 1200 | 300 | 8 | 3000 | **162.2** | 162.2, 159.9, 158.2, 156.9 | 30 |
| B5xr4 | 5 | 10 | 600 | 200 | 2400 | 600 | 8 | 6000 | **269.7** | 269.7, 266.3, 262.6, 260.0 | 37 |
| B5xr8 | 5 | 10 | 600 | 200 | 4800 | 1200 | 8 | 12000 | **OVERFLOW** (4 of 4) | | 38 |
| B6r | 5 | 10 | 400 | 200 | 2000 | 1500 | 8 | 10000 | **OVERFLOW** (4 of 4) | | 38 |

"clears boss of ante": highest ante whose boss (x2, scaling 1) requirement, **doubled again
when the board is on the Plasma Deck** (+0.30 log10; the previous version of this column
left the Plasma doubling out), is <= best L (one hand carrying the blind; subtract 0.6 if four
equal hands carry it).

Natural-economy rows (resources the shop economy can supply by ante A, section 5; abstract
slots): Bnat12 85.3 (boss of ante 24), Bnat20 92.3, Bnat38 91.5 (ante 25), Bnat38+Perkeo
(342 Planets, an UPPER bound, see section 5.1; the realistic Perkeo hoards of 5.1 are Bnat24+Perkeo 128.2 and Bnat16+Perkeo 141.3) 196.1 (runs 196.1, 188.1, 173.8, 167.6: the large
spread is the annealer's, not the economy's).

**Budgets that cannot reach 1e308 at all** (annealer, strict): every abstract row through
B5x2 (<= 2.1e210), every R row through B5xr4 (<= 5e269), and every natural-economy row. The
first resource set that overflows is the B5x4 class in the abstract table (1 run in 4; the
other three reach 284-287, i.e. within 20-24 orders of it) and **B5xr8 in the constructible-
slot table** (4800 levels, 1200 held Planets, 12000 scaler events together with 600 modified
cards, 200 duplicated cards): realistic slots, hand size and legendary costs move the overflow
class by a factor of about 2 in resources (B5x4 -> B5xr8) and cost 20-30 log10 at every
other budget (B4 118.7 -> B4r 95.4, B5x2 210.3 -> B5xr2 162.2), but they do not remove it.
Duplicate jokers (Ring Master) roughly add 30-75 to the exponent at equal budget (B4: 118.7 ->
194.1) but still do not overflow below the B6 resource class. The naneinf boundary therefore
sits at the resource class, not at any joker.

What this does NOT show (review findings, kept visible): the champions of the overflow rows
bank thousands of persistent scaler events (Glass Joker x4500, Hologram x750) and hundreds of
levels / Planets: those are resource classes the shop economy never delivers (section 5), not
boards a run can build. The Hit the Road and Campfire champions of the first version of this
table (x758 and x375) were NOT constructible (they reset every round / boss) and are gone;
after capping them the strict ceilings stayed within the annealer's run-to-run spread of the
old values (B2 95.6 -> 94.7, B4 119.6 -> 118.7, B5 155.4 -> 149.7, B5x2 203.2 -> 210.3) and the
overflow set lost one run (B5x4 3 of 4 -> 1 of 4): the caps cost little because Glass Joker,
Hologram, Canio and Lucky Cat carry the scaler hoard and they persist.

### 4.1 Distinct engines found (clustered by the piece that carries them)

| mechanism cluster | best L (budget) | construction (from the champion) | carried by |
|---|---|---|---|
| **Triboulet face-retrigger + Plasma** | 94.7 (B2), 118.7 (B4), 149.7 (B5); 93.4 (B2r), 95.4 (B4r), 162.2 (B5xr2), 269.7 (B5xr4) | Triboulet + Blueprint + Brainstorm + {Dusk, Seltzer, Sock and Buskin, Hanging Chad} (+ Ancient / Hologram / Glass scalers); hand of 5-9 identical Queen/King-of-spades glass + polychrome + red seal (Flush Five or Five of a Kind), steel Kings held, Plasma, last hand | B2: Triboulet 36 of 95, Plasma 44, glass 16, red seal 17; B5: Plasma 72, held Planets 53, Triboulet 21 |
| **No Triboulet** (Ancient / Idol / Photograph x-per-card) | 69.0 (B2), 98.5 (B4) | Ancient Joker (x1.5 per suit card) + Dusk + Hanging Chad + Blueprint + Brainstorm + Glass / Canio scalers; same card stack | Plasma 31, glass 16, red seal 11.5, scalers 7-15 |
| **No face x-joker at all** (Bloodstone + Oops, Baron, scalers) | 57.8 (B2), 81.8 (B4) | Bloodstone + Oops! All 6s + Dusk + Hack + Seltzer + Caino / Glass Joker / Hit the Road scalers, glass polychrome Hearts | Plasma 26, glass 15, scalers 9 |
| **Perkeo Planet hoard** | 196.1 (Bnat38+Perkeo), 210.3 (B5x2) | Perkeo + the Triboulet stack + 342-600 held Planets of the played hand (Flush / Full House), Observatory, Plasma | held Planets 120 of 196 (Plasma 95) |
| **Scaler hoard** (overflow classes only) | OVERFLOW (B6, B5x4/x8, B5xr8, B6r) | Hologram x750, Glass Joker x1100-4500, Canio, Lucky Cat banked to thousands of persistent events + Triboulet / Ancient stack, Perkeo for the Planets (the transient Hit the Road / Campfire hoards of the first version were not constructible and are capped) | (overflow: ablation not meaningful; at B5 the scaler state is worth 14.6 of 150) |
| **Held-card Baron / Mime** | never wins the search | the hand-built E01 (17.3, 38.8 with Plasma) is far below every annealer champion; Baron only appears as a minor piece (drop 4.9 at B5, 3.5 at B3) | |

Without Triboulet the ceiling falls 24 (B2) / 26 (B4) (70.6 / 92.5); banning Triboulet, Idol,
Ancient and Photograph falls 36 / 39 (58.8 / 80.0); banning Triboulet and Perkeo gives 72.1 / 87.8
(re-run with the transient scalers capped, 4 x 40 s each). Plasma is in every champion of B2 and above.

## 5. Reachability from play (task 4)

Method (`-- reach`, 1500 simulated runs, antes 1..38 = 113 shops): drive real runs through
`Game` itself (all content unlocked, Red Deck, White stake, every blind cleared by a one-card
play against a 0-chip requirement so the shop / pack RNG advances exactly as in play),
at every shop record the shop jokers, buy the ante voucher (so tier-2 vouchers unlock), open
and skip both boosters recording their full contents, take every The Soul and record which
legendary it gave. Optionally 4 extra rerolls per shop. This is an OPTIMISTIC availability
model: money is unconstrained, every offered piece is "obtainable", pools stay full
(nothing is bought), tags and skip economy are ignored.

Sightings per run over the whole of ante 1..38 (mean; per-ante rates are flat to rising):

| piece | no rerolls | 4 rerolls per shop | P(offered at least once by ante 12 / 24 / 38), 4 rerolls |
|---|---|---|---|
| Baron / Blueprint / Brainstorm (rare) | 0.5 each | 1.9 each | 0.50 / 0.72 / 0.84 ; 0.49 / 0.71 / 0.84 ; 0.51 / 0.73 / 0.86 |
| Mime (uncommon) | 0.84 | 3.2 | 0.67 / 0.88 / 0.95 |
| Dusk / Seltzer / Hack / Sock and Buskin (uncommon) | 0.83 each | 3.1-3.2 | 0.7 / 0.87 / 0.95 |
| Hanging Chad / Photograph (common) | 2.3 | 8.9 | 0.96 / 1.0 / 1.0 |
| Perkeo (via The Soul) | p = 0.16 by ante 38 | 0.15 | 0.05 / 0.10 / 0.15 |
| Triboulet (via The Soul) | 0.15 by ante 38 | 0.17 | 0.06 / 0.11 / 0.17 |
| any Soul (about 0.8 per run by ante 38; Soul is 1 of 5 legendaries) | | | 0.23 / 0.42 / 0.55 |
| negative-edition jokers | 0.57 (0.015/ante) | 2.2 (0.058/ante, with Hone / Glow Up) | |
| polychrome jokers | 2.5 | 9.5 | |
| Chariot / Justice (steel / glass, 1 card each) | 15 each | 36 each | |
| Deja Vu (red seal) / Cryptid (+2 copies) / Aura (random edition, polychrome 15%) / Wraith | 3.4 each | 3.4 each | 0.45 / 0.77 / 0.96 for Deja Vu |
| Standard-pack cards with a red seal / steel / glass / polychrome | 12.9 / 13.0 / 13.0 / 8.5 | same | random rank and suit |
| Celestial packs (Planets offered inside them) | 1.8 per ante (6.8) | same | |
| Telescope / Observatory vouchers | offered by ante 24 with p = 0.93 / 0.68 | | |

Distance of the engines, with the arithmetic:

* **E01 (Baron, Mime, Blueprint, Brainstorm + 7 steel red-seal Kings):** 4 jokers (3 rare), plus
  cards: one King + Chariot + Deja Vu + 3 Cryptid (Cryptid copies keep enhancement and seal:
  1 -> 3 -> 5 -> 7). That is 4 jokers + 5 consumables. Measured over 1500 seeds: all four
  jokers offered by ante 12 / 24 / 38: **0.1% / 1% / 4%** without rerolls, **8% / 30% / 58%**
  with 4 rerolls per shop (independence product; measured set completion: p10 ante 12, median ante 33). Three Cryptid by ante 38
  in about 65% of runs. It scores 17 (38 with Plasma): it clears the ante-16 boss (21.2)
  only with Plasma, and the ladder is at 196 by ante 33. By the time it is assembled the
  run is long over: **E01 is a mid-game engine, not a naneinf stepping stone.**
* **E05 / E03-class retrigger stacks (no legendary):** 4-5 uncommon jokers (each 3 per run
  with rerolls, each p >= 0.7 by ante 12) + one glass polychrome red-seal card duplicated
  4 times: Justice (36) + Deja Vu (3.4) + Aura for polychrome (3.4 x 15% = 0.5, so
  polychrome from Standard packs: 8.5) + 2 Cryptid (1 -> 5): a handful of specific consumables
  that have to land on one card. L = 17-19, +17 with Plasma.
* **Triboulet stack (E02, the strongest cheap board, L = 27.5, 55 with Plasma, 94.7 in the
  full B2 version):** needs a Soul that yields Triboulet (p = 0.15 by ante 38; expected 5 Souls
  per Triboulet = about 6 runs' worth), Blueprint + Brainstorm (both rare, 0.4-0.85), Sock,
  Chad, 5 identical glass / polychrome / red-seal Kings (Justice, Deja Vu, Cryptid x2 + Aura
  luck), 2-3 negative jokers (0.57-2.2 per run). Joint probability by ante 38 of
  Triboulet and both copies and Cryptid: about 0.15 x 0.4 x 0.4 x 0.65 = 1.6% without
  rerolls, about 10% with 4 rerolls per shop (0.17 x 0.84 x 0.86 x 0.79); the board that results (L 27-55) clears the
  boss of ante 18-20 at best.
* **Perkeo hoard (E06):** Perkeo (p = 0.16 by ante 38) + Telescope and Observatory (offered by
  ante 24 with p = 0.68, bought) + one Planet of the played hand. Perkeo adds one negative
  copy per shop exit, Blueprint and Brainstorm each add one more trigger, and a shop follows every
  blind: at most 3 copies x 3 shops = **9 Planets per ante from the ante it is assembled**.
  342 Planets (= 9 x 38) is the all-in-place-from-ante-1 limit, a hard UPPER bound that
  essentially no run approaches (5.1); it would be 0.176 x 342 = 60 log10 (120 with Plasma).
  Held Planets are not used, so no hand levels; planets of other types must be sold (Perkeo
  copies at random).
* **Hand levels:** 1.8 Celestial packs per ante, 6.8 Planets offered; with Telescope the first
  card of each pack is the played hand's Planet. About 2-3 levels per ante in ONE hand, 100
  levels by ante 38 and worth 1-3 log10: irrelevant for naneinf.
* **Scaler hoards:** Hologram +0.25 per card created (about 6-7 cards created per ante at best
  with Cryptid / DNA / Standard packs): 100 events = 15 antes of full effort for x26.
  Yorick +1 per 23 discards (about 12 discards per ante): x2 per ante.

The expected-resource ceilings by ante A (annealer budgets, my reading of the counts above;
`Bnat12/20/38`): by ante 12 (slots 5, hand 9, 25 mods, 4 duplicates, 35 levels, 4 Planets,
2 editions, 25 events): **85** (Triboulet-based); by ante 20: **92**;
by ante 38 without Perkeo: **92** (+ nothing: the resources saturate); by ante 38 with
Perkeo's 342 Planets: **196** (an upper bound, 5.1). All of them are beaten by the requirement ladder long before
they are assembled (ante-24 boss needs 77.5, ante-38 boss 289). **Minimum curriculum
distance to naneinf (L = 308):** the cheapest annealer budget that overflows needs about 2x
the ante-38 resource total of every countable resource at once (600 held Planets vs the 342
possible, 6000 scaler events vs a few hundred, 2400 levels vs about 100) plus Perkeo (the
abstract overflow champions also carry Triboulet, p about 2% jointly with luck; the
constructible-slot champions of B5xr8 / B6r use Perkeo alone, with Ancient / Hologram /
Glass Joker scalers, but need 4800 levels or 12000 scaler events). With the shop economy as it is, no run
of 38 antes can assemble it; naneinf here needs either a much better (non-natural) source of
Planet copies / scaler events or a resource class the simulator never offers.

### 5.1 The Perkeo hoard: how big, how likely (review finding 5)

`-- reach` (1500 runs) now prints the ante A at which Perkeo, Telescope AND Observatory have
all been offered. A hoard can only start then (buy Telescope, then Observatory; Perkeo from
a Soul), and a run that completes at ante A holds at most 9 x (39 - A) Planets by ante 38:

| complete by ante A | 4 | 8 | 12 | 16 | 24 | 38 |
|---|---|---|---|---|---|---|
| P(Perkeo + Telescope + Observatory all offered), 0 / 4 rerolls | 0 / 0 | 0 / 0.003 | 0.005 / 0.011 | 0.021 / 0.019 | 0.071 / 0.073 | 0.157 / 0.149 |
| hoard bound for those runs (at least) | 315 | 279 | 243 | 207 | 135 | 9 |
| + log10 from held Planets (x2 on Plasma) | 55 (111) | 49 (98) | 43 (86) | 36 (73) | 24 (48) | 1.6 (3.2) |

* P(Perkeo offered by ante 38) is 0.16 (0.15 with rerolls), but P(the whole Perkeo +
  Observatory set offered by ante 38) is the same 0.15-0.16 and P(by ante 24) is **0.07**; the
  expected maximum hoard over all runs is **20 Planets** (19.9 / 19.6), not 342. P(hoard bound
  >= 207) is 2%, P(>= 243) about 0.5-1%, P(>= 315) is 0 in 1500 runs.
* Annealer ceilings for the Perkeo rows, on the same budget accounting as `Bnat*`:

| row | Planets | P(run can have it) | best L | runs (4) |
|---|---|---|---|---|
| Bnat38 (no Perkeo hoard) | 10 | | 91.5 | 91.5, 89.4, 89.2, 83.8 |
| Bnat24+Perkeo (55 mods, 8 dup cards, 75 levels, 60 events) | 135 | 0.07 | 128.2 | 128.2, 121.1, 117.1, 101.3 |
| Bnat16+Perkeo (35 mods, 5 dup cards, 48 levels, 35 events) | 207 | 0.02 | 141.3 | 141.3, 140.6, 135.8, 129.8 |
| Bnat38+Perkeo, 342 Planets (all-in-place-from-ante-1 upper bound) | 342 | about 0 | 196.1 | 196.1, 188.1, 173.8, 167.6 |

So the best case the economy can ever supply, in a few percent of runs, is a board at 128-141
log10 (ladder: clears the boss of ante 28-29); the 196 of the 342-Planet row is a bound, not an
expectation. Even that is 170 log10 short of naneinf, and every such run needs Perkeo (a
Soul, p = 0.16) plus Telescope and Observatory early.

## 6. Where this project's current agent stands (task 5)

No final boards of winning runs are stored: `endless100.log` (not published) (100 games, endless,
net greedy) holds only the final ante per seed; `benchmarks/baselines/*.csv` hold seed / won /
final ante / blinds; `analysis/out/all_games.jsonl.gz` (500 games) is from an old engine
commit (`174dfc6`, Red / White), not replayable, with `final_score` = the round score only
(19 won games, log10 5.00-5.15 = clearing the ante-8 boss at 1e5). The neural net was not run
(CPU only rule). So the standing is placed through the ladder:

`-- agent` on `endless100.log` (mean final ante 9.87, max 12, won-by-8: 89 of 100):

| final ante | games | log10 boss requirement of the last cleared ante | log10 requirement of the ante it died in |
|---|---|---|---|
| 8 | 2 | 4.85 | 5.00 |
| 9 | 4 | 5.00 | 5.34 |
| 10 | 35 | 5.34 | 6.05 |
| 11 | 49 | 6.05 | 7.16 |
| 12 | 1 | 7.16 | 8.78 |

So the agent's boards deliver a ROUND score of 1e5-1e7 and a best hand of roughly 1e4.5-1e7;
on the common axis (log10 of one hand's score):

```
agent winning boards     4.5 - 7        |#
ladder, ante 12 boss     8.8
E01 baron/mime (5 slots) 17.3 ; 38.8 with Plasma
Triboulet stack (E02)    27.5
B0 ceiling (ante-8 resources) 32.1
B2 ceiling               94.7 (93.4 with <= 8 jokers, one legendary)
natural-economy ceiling by ante 38: 92 (<= 196 with Perkeo)
B5x4 / B5xr8 (first overflow classes) 308+
naneinf                  308.25
```

The agent sits 10-12 orders of magnitude below the cheapest engine in the library
(E05, 16.7, no legendary) and 25-28 below the ante-8-resource ceiling; the whole distance to
naneinf is about 300. The agent's boards at ante 10-11 are consistent with ordinary
non-exponential builds (additive + a few x-jokers).

## 7. Caveats and open items

* Review round 2 (all resolved above or here): Swashbuckler edition defect (section 1.3);
  non-finite env reward / observation (section 1.2); transient scalers capped (section 4);
  abstract versus constructible slots (R rows, section 4); Perkeo hoard presented as an upper
  bound with a distribution (section 5.1); Plasma doubling in the "clears boss" column (section 4).
  Still open on purpose: the budgets are cost ACCOUNTING, not game rules. Hand size 10 is not
  charged beyond the cap, legendaries are charged only as "at most one" in the R rows (the
  abstract rows get them free), and the persistent scalers (Hologram, Glass Joker, Canio,
  Lucky Cat) are still only bounded by their event counts.
* Ceilings are annealer lower bounds, luck-free (a Lucky-card or Bloodstone engine without
  Oops scores less here than its mean); the order of the played cards is the game's sorted
  order (a human can reorder the hand: Photograph-first engines can gain a little);
  hands above 8 cards use cards beyond the 8-slot static preview table via explicit subsets.
* The budgets are the author's accounting of cost, not a game rule; the reachability
  numbers (section 5) are the evidence for how large each resource can really get. Event
  costs of scalers are 1 per concrete action (23 for Yorick); Madness is excluded.
* Duplicate jokers (the `+dupJ` rows) assume Ring Master buys them and is then sold; the
  shop's duplicate probability is not modelled in `-- reach` (pools stay full).
* Golden trajectory fixtures were not regenerated: no episode reaches ante 21 or 256 held
  Planets (max final ante 8 in both fixtures).
