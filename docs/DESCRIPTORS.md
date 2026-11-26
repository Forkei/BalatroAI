# Semantic descriptor tables (Task D, decision D10)

The agent knows a joker only through a learned id embedding plus a few live
counters. A human reads the card. These tables give every catalog item a fixed
vector that states **what the item does**, derived from the engine itself so
it cannot drift from the simulation. They are static (built once, lazily, in
the Rust extension; ~1 s) and bit-identical across runs, threads and probe
seeds. No policy code was changed: the network engineer wires them in as a
zero-initialised additive branch on top of the id embedding.

Code: `engine/src/descriptors/` (probe harness), `engine-py/src/descriptors.rs`
(PyO3 export), `engine-py/python/descriptors.py` (helpers, audit CLI, this
report), tests `engine/tests/descriptors.rs` + `engine-py/python/tests/test_descriptors.py`.
Audit dumps (one line per item, non-zero columns only):
`docs/descriptors/{jokers,consumables,vouchers,boosters,enhancements,blinds,tags}.csv`
and `columns_*.csv` (column index, name, group).

## 1. API

```python
import balatro_env as be, descriptors as D          # engine-py/python/descriptors.py
cat, cols = be.desc_catalog()    # float32 [CATALOG_SIZE + 1, D]   (277 x 386 today)
blind, bcols = be.desc_blind()   # [N_BLINDS + 1, Db]  row = blind id (1-based, 0 = none)
tag, tcols   = be.desc_tag()     # [N_TAGS, Dt]        row = tag index (0-based)
vouch, vcols = be.desc_voucher() # [N_VOUCHERS + 1, Dv] row = 1-based voucher index
be.desc_catalog_blocks()         # [(class, start, end)] column slices of `cat`
be.desc_columns("joker")         # [(column, group)] (also consumable / voucher / booster /
                                 #  enhancement / blind / tag / catalog)
be.desc_deviations()             # engine-vs-Lua deviations the probes exposed (section 6)
D.torch_tables(device)           # the four tables as detached torch constants + names
D.alive_columns("catalog", "j")  # columns that are not constant over the joker rows
D.audit("j_baron")               # non-zero columns of one item
```

* `cat[i]` is the descriptor of catalog id `i` (`catalog_keys()[i]`); row 0 and
  the extra last row (the policy's `Embedding(CATALOG + 1)` has CATALOG + 1 rows)
  are zeros. Columns are **class-disjoint blocks** (`b:` base card, `j:` joker,
  `c:` consumable, `v:` voucher, `p:` booster pack, `m:` enhancement): a row is
  zero outside its own block, no column is shared between classes (D10).
  Slice with `D.blocks()["j"]` if you want only the joker block (260 columns).
* Tarots, planets and spectrals share the `c:` block; the voucher table is also
  exported separately (`desc_voucher`, 1-based like `voucher_emb`).
* Wiring (suggested, not done here): `Linear(D, d_model, bias=False)` with zero
  init, added to the id embedding of every token that carries a catalog id;
  `desc_blind[blind_id]` and `desc_tag[tag_idx]` through the global MLP.
  `D.alive_columns()` drops columns that are constant (31 dead joker columns
  today); the layout is kept roster-independent on purpose.

## 2. How a joker row is built

Three sources, all columns named and grouped (`be.desc_columns("joker")`):

1. **Probe fingerprint (primary)** - the engine's own code run over a fixed
   battery of synthetic, RNG-free contexts (`jprobe.rs`, `jflow.rs`):
   * **L1, direct `calculate_joker_at`** with the preview RNG (stateless, every
     draw answered by a constant): 12 canonical level-1 hand types (+ 5 extra
     plays: ace-high straight with faces, lone card, 2-card pair, trips, four
     Kings), *each scored rank x 4 suits*, *each suit x 2 ranks*, *each of the 8
     enhancements x 4 rank/suit combos*, first-vs-second scoring face card,
     Lucky-trigger card, rotating-target match / miss, each *held* rank,
     retriggers by rank, first / second slot and final hand, held retrigger,
     other-joker rarity 1..4, Blueprint / Brainstorm against a reference joker,
     end of round (win / boss), open booster, setting blind (small / boss),
     sell, discard, after-hand: ~210 contexts, run twice (luck gates shut /
     certain). 17 state variables (discards, hands, dollars, deck size, joker
     count, hand-type played counts, tarots used, skips, enhanced / stone / steel
     tallies, deck size, hands played, held colours, held count, ...) are varied
     low -> high over every canonical play ("dependence" columns `d_*`), and the
     round-end dollar-bonus inputs (`dd_*`). Creators additionally get their
     *trigger condition* from the same battery: `h_creates_low_dollars` (creates
     at $0 but not at $40: Vagabond), `h_creates_high_dollars`, and
     `h_creates_needs_ace` (an ace-high straight creates, the same-shape straight
     without an Ace does not: Superposition).
   * **L2, a real `Game`** (`jflow.rs`): 36 flows - add to deck, blind start
     (small / boss, with and without free slots), nine kinds of play, discards,
     round end (win / boss / loss), whole 6-round cycles, sell (self, other,
     during a boss), skip, reroll, open + skip a pack, use a planet / tarot /
     Hanged Man (Glass / face) / Familiar, end shop. Each flow runs with the
     joker and with a plain `j_joker` in its place; the column is the *difference*
     of 27 observable fields (money, hand size, hands, discards, slots, joker /
     consumable / card counts, enhancements, Gold cards, perma-chips, hand
     levels, interest, bankrupt-at, free rerolls, tags, boss disabled, blind
     chips, sell values, game over, Showman), under luck gates held shut
     (`prob_normal = 0`) and open (`1e9`) so nothing depends on a roll.
   * **Scaling = "state after N triggers"**: 26 triggers (nine kinds of play,
     discards (1, faces, 25), sell another joker, planet, tarot, Hanged Man,
     Familiar, skip blind, reroll, skip pack, round end, boss end, 6 rounds).
     The joker's own *value* (best-hand log gain, sell value, round-end
     payout) is measured under **fixed neutral globals** so it only moves when
     the joker's own state moves; `s_<trigger>` is the gain per trigger,
     `s_kind_{chips,mult,xmult}` which component grows, `s_curve` how the 5-trigger
     mean compares with the first (0 = linear), `x_expires_{plays,rounds}`
     whether the joker leaves the board by itself.
   * **Rule changers** (`rule_*`): hand evaluation under the engine's own
     `EvalContext` (Four Fingers, Shortcut, Smeared), scoring set under Splash,
     the engine's Pareidolia / Showman flags, a free Planet card under Astronomer.
   * **Luck**: a response that differs between the two luck modes sets
     `luck_gated`; `luck_p` is the trigger probability, found by scanning
     `prob_normal` over a grid (the preview draw is the largest value the real
     generator can return, so an event fires iff `k >= odds`); `luck_random_amount`
     marks a random amount without a gate (Misprint). The response columns
     describe the **luck-certain** case, so a Bloodstone is not inert.
2. **Flag layer (secondary)** - `jflags.rs`, ~20 hand-reviewed bits each with a
   `card.lua:line` cite in the source: what is *created* (tarot / spectral /
   joker / playing card / consumable copy / tag), needs a free slot, destroys a
   joker / card, scales on destruction, copier, position-dependent, acts on the
   boss blind / on small-big blinds, first-hand-only, rotating target (Idol,
   Ancient, Castle, Mail-In Rebate, To Do List), reads dollars, availability
   gates (needs a Steel / Stone / Lucky / Gold / Glass card in the deck; Gros
   Michel extinction), plus the prototype fields (rarity one-hot, cost, Blueprint /
   eternal / perishable compat, locked) read from `content.rs` (game.lua:368-526).
3. **Hand-reviewed expectations for the probe columns** (`REVIEWED` in
   `jflags.rs`, ~45 entries) are *not* exported; the tests check that the probe
   lights exactly the jokers the review (card.lua) says (D10 step 3).

### Encoders (fixed, odd, monotone)

`enc(x, s) = sign(x) * ln(1+|x|) / ln(1+s)`: chips s=300, mult s=50, xmult-1
s=3 (x4 -> 1), dollars s=20, counts s=5 (small counts / parameter deltas s=3),
`gain(chips, mult, x) = ln((100+c)(10+m)x / (100*10))` - the relative score
gain at a reference 100x10 hand, clipped to +-1.5. Probabilities are raw.
"Dependence" columns `d_<var>` are `gain(high state) - gain(low state)` (so
Banner `d_discards_left` is +0.64, Mystic Summit -0.92: more discards help the
first, hurt the second).

## 3. The other tables

* **Consumables (52)** - `consumable_obs`: use the card on a fixed hand with 5
  jokers; diff by card identity: enhancement / suit / seal / edition /
  rank changes, destroyed / created cards (faces, aces, enhanced), money, hand
  size, jokers created / destroyed / editioned, consumables created, planet hand
  one-hot + chips / mult per level (Black Hole = all). Random outcomes
  (`c_random_outcome`, `ct_suit_random`, `ct_rank_random`) are found by
  comparing six fixed seeds; only what every seed agrees on is kept (Sigil / Ouija
  carry "random suit / rank", never a specific one). Wheel of Fortune carries
  `c_luck_gated`, `c_luck_p = 1/4`. Flags: needs joker / free joker slot / free
  consumable slot / has a downside (card.lua:1523-1583, :1424-1520).
* **Vouchers (32)** - buy it in a real shop and diff 14 parameters (hands,
  discards, hand size, joker / consumable / shop slots, interest cap, tarot /
  planet / edition / playing-card rates, discount, reroll cost, ante) + family
  one-hot (16 base/upgrade pairs, `v_tier2` = has a prerequisite; the
  prerequisite of an upgrade is the voucher before it) + flags for effects at
  sites the engine does not model (Telescope / Omen Globe packs, Observatory,
  Director's Cut / Retcon).
* **Boosters (32)** - open the pack: kind, cards, choices, pick fraction, jumbo /
  mega, deals a hand, cost, weight.
* **Enhancements (8)** - the engine's `Card` getters: chips, mult (certain-luck),
  xmult, dollars when played, held xmult, held dollars at round end (real
  round-end flow), wild, stone, luck odds (scanned), glass break 1/4.
* **Blinds (30 incl. Small / Big)** - chip multiplier, reward, boss / showdown,
  min ante, debuff class (suit / face / min cards), plus probes on a real boss
  round vs a Small Blind baseline: hands, discards, hand size, debuffed cards /
  jokers, face-down cards (mean over eight fixed seeds), forced cards, joker
  shuffle, score ratio on a Pair (Flint), rejects (small hand = Psychic,
  repeated type = Eye, other type = Mouth), money on play (Tooth, Ox), hand-level
  loss (Arm), held cards discarded (Hook), cards after a play (Serpent). Flags
  with `blind.lua:line` cites for what a probe cannot show (Pillar, Hook, ...).
* **Tags (24)** - `tag.lua` timing type (immediate, new-blind-choice, eval,
  shop, ...), the money / levels / spawn / hand-size parameters from the
  prototype config, edition, min ante, "modelled in the sim" (8 of 24),
  and hand-reviewed gives-joker / gives-pack / voucher / boss-reroll / free-shop
  / copies-tag flags. There is deliberately **no tag probability column**: the
  prototype `odds` field (Rare 3, Negative 5, Foil 2, ...) is never read by
  tag.lua (the store_joker_create / store_joker_modify branches, tag.lua:344-431,
  always fire), so exporting it would describe a luck gate that does not exist.

## 4. Validation (all green)

`cargo test --release --test descriptors` (20 tests), `--test descriptor_deviations` (5 tests, one minimal reproduction per deviation in section 6, pinned so a fix makes them fail loudly) and
`pytest engine-py/python/tests/test_descriptors.py` (11 tests):

* **(a) determinism, no RNG use**: two fresh builds are bit-equal; four builds
  from concurrent threads are bit-equal; the whole joker / consumable / blind
  tables are **bit-identical when every probe game is rebuilt from a different
  seed** (this test found three seed dependences while the harness was written:
  To Do List's random hand, Riff-raff's random created jokers leaking into hands /
  discards, Sigil / Ouija / The Wheel / The Mark - all removed by pinning the
  target, probing with slots full, and fixed-seed means); L1 never constructs a
  real RNG (source check) and the preview RNG's digest never moves; two separate
  processes hash identically in Python.
* **(b) non-degeneracy**: every joker has a behavioural (non-prototype) signal;
  **no two jokers share an identical row, prototype bits (rarity, cost, compat)
  excluded from the comparison** (0 collisions of 150; Superposition and Vagabond
  collided until the trigger-condition columns `h_creates_needs_ace` and
  `h_creates_low_dollars` were added, see section 2); every consumable,
  voucher, booster, enhancement, blind and tag row is non-zero; padding rows are
  zero; class blocks are disjoint.
* **(c) spot truth**: ~110 distinct jokers referenced against specific columns with the
  `card.lua:line` in the test comment (Joker +4 mult, Greedy +3 per Diamond, Baron
  x1.5 per held King, Blueprint copy flag, Egg +$3 sell value, Constellation +0.1
  per planet = ln 1.1, Hologram +0.25 per added card, Banner +30 per discard,
  Bloodstone 1/2 x1.5, Gros Michel 1/6, Cavendish 1/1000, Space Joker 1/4, ...) and
  the other tables (planet chips/mult per level, enhancement tarots, Hermit,
  Wraith, Immolate, vouchers, pack sizes, enhancements, 12 boss behaviours, tags).
* **(d) flag / probe agreement**: for ~45 reviewed (probe column, jokers) pairs
  the probe lights exactly the reviewed set; one exception (Bootstraps, a
  simulation bug). Creator / destroyer flags are cross-checked both ways against
  the probe columns; consumable and blind flags are asserted too.
* **(e) identical across runs / threads / processes**: see (a).
* **(f) Lua-driven completeness** (`every_joker_the_lua_scores_has_a_scoring_column`):
  card.lua's name-keyed joker_main branches are parsed (every joker whose branch
  returns `chip_mod` / `mult_mod` / `Xmult_mod`); each must light at least one
  probe scoring column unless it is a documented engine deviation. This is the
  check that finds a joker whose Lua effect the engine never runs (Stuntman,
  section 6); mutation-checked by removing Stuntman from `ENGINE_DEVIATIONS`.
  `tag_columns_come_only_from_config_fields_the_lua_reads` does the same for
  tags: every config field behind a `tc_*` column must be read by tag.lua.

## 5. Reading a row

```
python engine-py/python/descriptors.py --audit j_bloodstone
j:c_xmult 0.2925        # x1.5 on a scored card
j:c_suit_hearts 1.0     # ... that is a Heart
j:c_enh_wild 1.0        # ... or a Wild Card
j:luck_gated 1.0
j:luck_p 0.5            # 1 in 2
j:proto_rarity_uncommon 1.0, j:proto_cost 0.683, ... (prototype bits)
```
`Wild` lights every suit because a Wild Card *is* every suit (card.lua:4065).
Rank / suit / enhancement columns are lit only when the response does not depend
on the other two properties (a Wrathful Joker does not light rank columns).

## 6. Engine-vs-Lua deviations the probes exposed (simulation bugs)

These were **not** descriptor problems: the engine did something different from
`vendor/balatro_src` and the dark probe columns were how they were found. All of
them are fixed by the joker-branch fidelity sweep (the development log
section 14, "Joker-branch fidelity sweep"), each with an oracle scenario that fails
on the old engine (`--features legacy_sweep_fixes`) and passes now;
`ENGINE_DEVIATIONS` in `engine/src/descriptors/jflags.rs` is empty.

1. **Bootstraps was inert** (card.lua:4046: +2 mult per $5 owned): it read a
   `Joker::chips` snapshot nothing refreshed. Now reads `G.GAME.dollars +
   dollar_buffer` like Bull.
2. **Matador never paid** (card.lua:2736 / :3719: +$8 when the boss ability
   triggered / a hand was debuffed): `Kind::Matador` had no branch and
   `debuffed_hand` was never dispatched.
3. **Caino ignored consumable destruction** (card.lua:1368-1371 dispatches
   `remove_playing_cards` after Hanged Man / Familiar / Grim / Incantation /
   Immolate).
4. **The Wheel ignored `probabilities.normal`** (blind.lua:608).
5. **Stuntman never gave its chips**: fixed earlier (wave 6).
6. Observatory, Director's Cut, Retcon: implemented by the skip-tag / boss
   reroll work (the development log section 9).

## 7. Usefulness check (no GPU)

<!-- GENERATED BELOW: python engine-py/python/descriptors.py --write-docs docs/DESCRIPTORS.md -->

### Table sizes

| table | rows | columns (D) |
|---|---|---|
| catalog (id-indexed, all classes) | 277 | 386 |
| blind | 31 | 41 |
| tag | 24 | 35 |
| voucher | 33 | 37 |
| catalog block `b:` | - | 1 |
| catalog block `j:` | - | 260 |
| catalog block `c:` | - | 63 |
| catalog block `v:` | - | 37 |
| catalog block `p:` | - | 14 |
| catalog block `m:` | - | 11 |

### Joker column groups

| group | columns | first columns |
|---|---|---|
| `hand` | 31 | `h_chips_mean`, `h_mult_mean`, `h_xmult_mean`, `h_dollars_mean`, `h_chips_max`, `h_mult_max`, ... |
| `card` | 34 | `c_chips`, `c_mult`, `c_xmult`, `c_dollars`, `c_rank_2`, `c_rank_3`, ... |
| `held` | 10 | `k_mult`, `k_xmult`, `k_dollars`, `k_rank_low`, `k_rank_mid`, `k_rank_ten`, ... |
| `retrig` | 11 | `r_count`, `r_rank_low`, `r_rank_mid`, `r_rank_ten`, `r_rank_jack`, `r_rank_queen`, ... |
| `joker` | 7 | `o_boosts_common`, `o_boosts_uncommon`, `o_boosts_rare`, `o_boosts_legendary`, `o_xmult`, `o_copies_right`, ... |
| `dep` | 22 | `d_discards_left`, `d_hands_left`, `d_dollars`, `d_deck_count`, `d_joker_count`, `d_hand_played_count`, ... |
| `ctx` | 8 | `x_eor_destroys_self`, `x_eor_creates`, `x_eor_dollars`, `x_booster_creates`, `x_setblind_creates`, `x_sell_effect`, ... |
| `luck` | 5 | `luck_gated`, `luck_p`, `luck_random_amount`, `luck_draws`, `luck_gated_flow` |
| `add` | 10 | `a_hand_size`, `a_hands`, `a_discards`, `a_joker_slots`, `a_cons_slots`, `a_interest`, ... |
| `rule` | 7 | `rule_four_fingers`, `rule_shortcut`, `rule_smeared`, `rule_splash`, `rule_pareidolia`, `rule_showman`, ... |
| `blind` | 10 | `b_hands`, `b_discards`, `b_dollars`, `b_jokers`, `b_cons`, `b_cards`, ... |
| `play` | 11 | `p_cons`, `p_cards`, `p_enh`, `p_gold`, `p_perma`, `p_levels`, ... |
| `disc` | 5 | `dc_dollars`, `dc_cards`, `dc_levels`, `dc_cons`, `dc_hand_size` |
| `eor` | 10 | `e_dollars`, `e_dollars_boss_extra`, `e_sell_total`, `e_jokers`, `e_hand_size`, `e_cons`, ... |
| `sell` | 5 | `s_dollars`, `s_tags`, `s_jokers`, `s_cons`, `s_boss_disabled` |
| `misc` | 12 | `k_skip_tags`, `k_skip_dollars`, `k_reroll_dollars`, `k_reroll_free`, `k_pack_cons`, `k_pack_dollars`, ... |
| `scale` | 34 | `s_play_pair`, `s_play_face_pair`, `s_play_two_pair`, `s_play_straight`, `s_play_flush`, `s_play_4_cards`, ... |
| `proto` | 9 | `proto_rarity_common`, `proto_rarity_uncommon`, `proto_rarity_rare`, `proto_rarity_legendary`, `proto_cost`, `proto_blueprint_compat`, ... |
| `flag` | 19 | `f_creates_tarot`, `f_creates_spectral`, `f_creates_joker`, `f_creates_playing_card`, `f_copies_consumable`, `f_creates_tag`, ... |

### Nearest neighbours (cosine over the joker block, 3 per joker)

| joker | nearest 1 | nearest 2 | nearest 3 |
|---|---|---|---|
| Joker | Supernova (0.98) | Abstract Joker (0.98) | Misprint (0.94) |
| Greedy Joker | Wrathful Joker (0.85) | Lusty Joker (0.85) | Gluttonous Joker (0.85) |
| Lusty Joker | Greedy Joker (0.85) | Wrathful Joker (0.85) | Gluttonous Joker (0.85) |
| Wrathful Joker | Greedy Joker (0.85) | Lusty Joker (0.85) | Gluttonous Joker (0.85) |
| Gluttonous Joker | Greedy Joker (0.85) | Lusty Joker (0.85) | Wrathful Joker (0.85) |
| Jolly Joker | Zany Joker (0.92) | Sly Joker (0.92) | Joker (0.87) |
| Zany Joker | Jolly Joker (0.92) | Wily Joker (0.88) | Sly Joker (0.82) |
| Mad Joker | Clever Joker (0.87) | Jolly Joker (0.79) | Zany Joker (0.77) |
| Crazy Joker | Devious Joker (0.85) | Fortune Teller (0.79) | Droll Joker (0.77) |
| Droll Joker | Crafty Joker (0.88) | The Tribe (0.78) | Crazy Joker (0.77) |
| Sly Joker | Wily Joker (0.92) | Jolly Joker (0.92) | Banner (0.87) |
| Wily Joker | Sly Joker (0.92) | Zany Joker (0.88) | Jolly Joker (0.82) |
| Clever Joker | Mad Joker (0.87) | Sly Joker (0.79) | Wily Joker (0.78) |
| Devious Joker | Crazy Joker (0.85) | Crafty Joker (0.79) | Runner (0.78) |
| Crafty Joker | Droll Joker (0.88) | Devious Joker (0.79) | The Tribe (0.75) |
| Half Joker | Fortune Teller (0.86) | Mystic Summit (0.85) | Crazy Joker (0.75) |
| Joker Stencil | Ramen (0.84) | Bull (0.79) | Supernova (0.78) |
| Four Fingers | Cloud 9 (0.82) | To the Moon (0.81) | Shortcut (0.78) |
| Mime | Hack (0.82) | Dusk (0.82) | Marble Joker (0.72) |
| Credit Card | Juggler (0.83) | Drunkard (0.83) | Golden Joker (0.78) |
| Ceremonial Dagger | Flash Card (0.83) | Madness (0.71) | Constellation (0.68) |
| Banner | Blue Joker (0.98) | Joker (0.92) | Supernova (0.92) |
| Mystic Summit | Fortune Teller (0.89) | Half Joker (0.85) | Faceless Joker (0.78) |
| Marble Joker | Certificate (0.79) | Hack (0.72) | Mime (0.72) |
| Loyalty Card | Card Sharp (0.81) | Steel Joker (0.76) | Acrobat (0.76) |
| 8 Ball | Hallucination (0.85) | Business Card (0.66) | Superposition (0.65) |
| Misprint | Joker (0.94) | Abstract Joker (0.93) | Supernova (0.93) |
| Dusk | Hack (0.82) | Mime (0.82) | Marble Joker (0.72) |
| Raised Fist | Reserved Parking (0.69) | Shoot the Moon (0.65) | Faceless Joker (0.58) |
| Chaos the Clown | Juggler (0.77) | Drunkard (0.77) | Golden Joker (0.74) |
| Fibonacci | Odd Todd (0.66) | Scholar (0.61) | Hack (0.60) |
| Steel Joker | Card Sharp (0.79) | Stone Joker (0.79) | Loyalty Card (0.76) |
| Scary Face | Smiley Face (0.96) | Photograph (0.90) | Business Card (0.79) |
| Abstract Joker | Joker (0.98) | Supernova (0.97) | Misprint (0.93) |
| Delayed Gratification | Golden Joker (0.91) | Juggler (0.85) | Drunkard (0.85) |
| Hack | Dusk (0.82) | Mime (0.82) | Cloud 9 (0.73) |
| Pareidolia | Cloud 9 (0.81) | To the Moon (0.81) | Four Fingers (0.77) |
| Gros Michel | Cavendish (0.93) | Misprint (0.85) | Abstract Joker (0.83) |
| Even Steven | Walkie Talkie (0.82) | Faceless Joker (0.65) | Scholar (0.60) |
| Odd Todd | Scholar (0.75) | Fibonacci (0.66) | Faceless Joker (0.64) |
| Scholar | Faceless Joker (0.83) | Walkie Talkie (0.76) | Fortune Teller (0.76) |
| Business Card | Smiley Face (0.80) | Scary Face (0.79) | Photograph (0.75) |
| Supernova | Joker (0.98) | Abstract Joker (0.97) | Misprint (0.93) |
| Ride the Bus | Green Joker (0.97) | Joker (0.87) | Supernova (0.85) |
| Space Joker | Bull (0.82) | Joker (0.82) | Supernova (0.80) |
| Egg | Gift Card (0.83) | Juggler (0.65) | Drunkard (0.65) |
| Burglar | Hack (0.72) | Dusk (0.72) | Mime (0.72) |
| Blackboard | Card Sharp (0.78) | Loyalty Card (0.75) | Throwback (0.74) |
| Runner | Square Joker (0.82) | Devious Joker (0.78) | Crazy Joker (0.69) |
| Ice Cream | Banner (0.89) | Blue Joker (0.89) | Joker (0.83) |
| DNA | Certificate (0.67) | Baron (0.64) | Baseball Card (0.64) |
| Splash | Juggler (0.84) | Drunkard (0.84) | Golden Joker (0.81) |
| Blue Joker | Banner (0.98) | Joker (0.92) | Supernova (0.91) |
| Sixth Sense | Trading Card (0.66) | Seance (0.62) | Cloud 9 (0.57) |
| Constellation | Hologram (0.97) | Vampire (0.86) | Lucky Cat (0.84) |
| Hiker | The Idol (0.91) | Ancient Joker (0.89) | Fibonacci (0.54) |
| Faceless Joker | Mail-In Rebate (0.91) | Fortune Teller (0.84) | Scholar (0.83) |
| Green Joker | Ride the Bus (0.97) | Joker (0.90) | Supernova (0.88) |
| Superposition | Vagabond (0.76) | Faceless Joker (0.69) | Hallucination (0.66) |
| To Do List | Joker (0.90) | Supernova (0.89) | Abstract Joker (0.87) |
| Cavendish | Gros Michel (0.93) | Supernova (0.78) | Misprint (0.78) |
| Card Sharp | Loyalty Card (0.81) | Throwback (0.79) | Steel Joker (0.79) |
| Red Card | Square Joker (0.78) | Flash Card (0.78) | Ceremonial Dagger (0.66) |
| Madness | Constellation (0.77) | Hologram (0.75) | Ceremonial Dagger (0.71) |
| Square Joker | Runner (0.82) | Red Card (0.78) | Wee Joker (0.75) |
| Seance | Vagabond (0.65) | Hack (0.64) | Mime (0.64) |
| Riff-raff | Faceless Joker (0.71) | Superposition (0.65) | Fortune Teller (0.65) |
| Vampire | Constellation (0.86) | Hologram (0.83) | Lucky Cat (0.73) |
| Shortcut | Cloud 9 (0.82) | To the Moon (0.81) | Four Fingers (0.78) |
| Hologram | Constellation (0.97) | Vampire (0.83) | Lucky Cat (0.82) |
| Vagabond | Superposition (0.76) | Baron (0.65) | Baseball Card (0.65) |
| Baron | Baseball Card (0.81) | Burnt Joker (0.79) | Campfire (0.75) |
| Cloud 9 | To the Moon (0.93) | Four Fingers (0.82) | Shortcut (0.82) |
| Rocket | Constellation (0.65) | Flash Card (0.65) | Hologram (0.63) |
| Obelisk | Green Joker (0.86) | Ride the Bus (0.83) | Joker (0.82) |
| Midas Mask | Cloud 9 (0.74) | To the Moon (0.73) | Four Fingers (0.70) |
| Luchador | Matador (0.67) | Hack (0.62) | Mime (0.62) |
| Photograph | Smiley Face (0.91) | Scary Face (0.90) | Business Card (0.75) |
| Gift Card | Egg (0.83) | Cloud 9 (0.71) | To the Moon (0.71) |
| Turtle Bean | Troubadour (0.55) | Cloud 9 (0.46) | To the Moon (0.45) |
| Erosion | Card Sharp (0.69) | Half Joker (0.68) | Mystic Summit (0.68) |
| Reserved Parking | Raised Fist (0.69) | Shoot the Moon (0.66) | Faceless Joker (0.65) |
| Mail-In Rebate | Faceless Joker (0.91) | Fortune Teller (0.76) | Scholar (0.75) |
| To the Moon | Cloud 9 (0.93) | Four Fingers (0.81) | Shortcut (0.81) |
| Hallucination | 8 Ball (0.85) | Business Card (0.69) | Superposition (0.66) |
| Fortune Teller | Mystic Summit (0.89) | Half Joker (0.86) | Faceless Joker (0.84) |
| Juggler | Drunkard (0.93) | Golden Joker (0.89) | Delayed Gratification (0.85) |
| Drunkard | Juggler (0.93) | Golden Joker (0.89) | Delayed Gratification (0.85) |
| Stone Joker | Steel Joker (0.79) | Card Sharp (0.70) | Throwback (0.68) |
| Golden Joker | Delayed Gratification (0.91) | Drunkard (0.89) | Juggler (0.89) |
| Lucky Cat | Constellation (0.84) | Glass Joker (0.83) | Hologram (0.82) |
| Baseball Card | Baron (0.81) | Burnt Joker (0.79) | Campfire (0.75) |
| Bull | Bootstraps (0.92) | Banner (0.90) | Blue Joker (0.90) |
| Diet Cola | Luchador (0.61) | Hack (0.61) | Mime (0.61) |
| Trading Card | Cloud 9 (0.76) | To the Moon (0.75) | Four Fingers (0.72) |
| Flash Card | Ceremonial Dagger (0.83) | Constellation (0.81) | Hologram (0.79) |
| Popcorn | Abstract Joker (0.88) | Joker (0.87) | Supernova (0.87) |
| Spare Trousers | Flash Card (0.79) | Mad Joker (0.68) | Ceremonial Dagger (0.66) |
| Ancient Joker | The Idol (0.95) | Hiker (0.89) | Even Steven (0.49) |
| Ramen | Joker Stencil (0.84) | Bull (0.83) | Supernova (0.82) |
| Walkie Talkie | Even Steven (0.82) | Faceless Joker (0.77) | Scholar (0.76) |
| Seltzer | Hanging Chad (0.76) | Sock and Buskin (0.66) | Hack (0.57) |
| Castle | Constellation (0.73) | Square Joker (0.73) | Flash Card (0.73) |
| Smiley Face | Scary Face (0.96) | Photograph (0.91) | Business Card (0.80) |
| Campfire | Hit the Road (0.92) | Yorick (0.77) | Constellation (0.75) |
| Golden Ticket | Swashbuckler (0.75) | Shoot the Moon (0.73) | Faceless Joker (0.71) |
| Mr. Bones | Satellite (0.75) | Astronomer (0.70) | Smeared Joker (0.70) |
| Acrobat | Throwback (0.88) | Card Sharp (0.79) | Loyalty Card (0.76) |
| Sock and Buskin | Satellite (0.70) | Hanging Chad (0.70) | Throwback (0.70) |
| Swashbuckler | Shoot the Moon (0.81) | Faceless Joker (0.79) | Golden Ticket (0.75) |
| Troubadour | Satellite (0.87) | Astronomer (0.81) | Smeared Joker (0.81) |
| Certificate | Marble Joker (0.79) | Satellite (0.74) | Throwback (0.74) |
| Smeared Joker | Satellite (0.88) | Astronomer (0.82) | Showman (0.81) |
| Throwback | Acrobat (0.88) | Card Sharp (0.79) | Satellite (0.77) |
| Hanging Chad | Seltzer (0.76) | Sock and Buskin (0.70) | Swashbuckler (0.57) |
| Rough Gem | Onyx Agate (0.84) | Arrowhead (0.83) | Bloodstone (0.79) |
| Bloodstone | Rough Gem (0.79) | Onyx Agate (0.78) | Arrowhead (0.77) |
| Arrowhead | Rough Gem (0.83) | Onyx Agate (0.82) | Bloodstone (0.77) |
| Onyx Agate | Rough Gem (0.84) | Arrowhead (0.82) | Gluttonous Joker (0.79) |
| Glass Joker | Lucky Cat (0.83) | Constellation (0.72) | Hologram (0.70) |
| Showman | Satellite (0.88) | Astronomer (0.81) | Smeared Joker (0.81) |
| Flower Pot | Seeing Double (0.95) | The Family (0.76) | The Trio (0.74) |
| Blueprint | Brainstorm (0.88) | Burnt Joker (0.79) | Hit the Road (0.68) |
| Wee Joker | Hit the Road (0.78) | Square Joker (0.75) | Burnt Joker (0.74) |
| Merry Andy | Satellite (0.86) | Astronomer (0.80) | Smeared Joker (0.80) |
| Oops! All 6s | Satellite (0.84) | Smeared Joker (0.78) | Astronomer (0.78) |
| The Idol | Ancient Joker (0.95) | Hiker (0.91) | Fibonacci (0.54) |
| Seeing Double | Flower Pot (0.95) | The Duo (0.78) | The Trio (0.76) |
| Matador | Rough Gem (0.73) | Satellite (0.73) | Throwback (0.72) |
| Hit the Road | Campfire (0.92) | Yorick (0.83) | Burnt Joker (0.83) |
| The Duo | The Trio (0.92) | Jolly Joker (0.84) | Sly Joker (0.82) |
| The Trio | The Duo (0.92) | The Family (0.88) | Zany Joker (0.78) |
| The Family | The Trio (0.88) | The Duo (0.78) | The Order (0.77) |
| The Order | Driver's License (0.79) | The Tribe (0.79) | The Family (0.77) |
| The Tribe | The Order (0.79) | Droll Joker (0.78) | Crafty Joker (0.75) |
| Stuntman | Banner (0.89) | Blue Joker (0.89) | Bull (0.86) |
| Invisible Joker | Burnt Joker (0.67) | Hit the Road (0.58) | Blueprint (0.56) |
| Brainstorm | Blueprint (0.88) | Burnt Joker (0.79) | Hit the Road (0.68) |
| Satellite | Astronomer (0.88) | Smeared Joker (0.88) | Showman (0.88) |
| Shoot the Moon | Swashbuckler (0.81) | Faceless Joker (0.77) | Golden Ticket (0.73) |
| Driver's License | The Order (0.79) | Burnt Joker (0.78) | The Family (0.75) |
| Cartomancer | Marble Joker (0.71) | Satellite (0.70) | Throwback (0.69) |
| Astronomer | Satellite (0.88) | Smeared Joker (0.82) | Showman (0.81) |
| Burnt Joker | Hit the Road (0.83) | Baseball Card (0.79) | Baron (0.79) |
| Bootstraps | Bull (0.92) | Abstract Joker (0.87) | Supernova (0.86) |
| Caino | Yorick (0.89) | Hit the Road (0.79) | Campfire (0.73) |
| Triboulet | Perkeo (0.76) | Yorick (0.72) | Smiley Face (0.70) |
| Yorick | Caino (0.89) | Hit the Road (0.83) | Campfire (0.77) |
| Chicot | Perkeo (0.68) | Triboulet (0.65) | Yorick (0.64) |
| Perkeo | Triboulet (0.76) | Yorick (0.75) | Burnt Joker (0.72) |

### Do the classes cluster?

| class | members | mean share of the 3 nearest neighbours in the same class | share expected by chance |
|---|---|---|---|
| multiplicative | 34 | 0.67 | 0.23 |
| additive | 52 | 0.79 | 0.35 |
| suit_keyed | 8 | 1.00 | 0.05 |
| hand_type_keyed | 21 | 0.79 | 0.14 |

### Additive vs multiplicative: separating dimensions

52 additive jokers (+chips / +mult only, probe-derived) vs 34 multiplicative jokers (any xmult response, hand / card / held / scaling). A column *separates* the two when its non-zero rate differs by at least 0.25 between the groups.

* columns with a non-zero-rate gap >= 0.25: **7** of 260
* columns with a gap >= 0.50: **1**
* columns that are non-zero for at least one joker: 231 of 260

The classes are read off these same probe columns, so for them the gap is partly by construction; the non-circular evidence is the neighbour-share table above, which uses every column. The kind of response (xmult vs +mult / +chips) is carried by 7 xmult-specific columns (`h_xmult_mean`, `h_xmult_max`, `pot_xmult`, `c_xmult`, `k_xmult`, `o_xmult`, `s_kind_xmult`) against 13 +mult / +chips ones, spread over the hand, scored-card, held-card, other-joker and scaling families.

| column | non-zero rate additive | non-zero rate multiplicative | mean value (additive / multiplicative, non-zero only) |
|---|---|---|---|
| `pot_xmult` | 0.00 | 0.53 | 0.00 / 0.72 |
| `pot_mult` | 0.37 | 0.00 | 0.61 / 0.00 |
| `s_kind_xmult` | 0.00 | 0.35 | 0.00 / 1.00 |
| `h_xmult_mean` | 0.00 | 0.32 | 0.00 / 0.45 |
| `h_xmult_max` | 0.00 | 0.32 | 0.00 / 0.68 |
| `h_mult_mean` | 0.29 | 0.00 | 0.39 / 0.00 |
| `h_mult_max` | 0.29 | 0.00 | 0.48 / 0.00 |
| `h_fires_flush_house` | 0.44 | 0.21 | 1.00 / 1.00 |
| `pot_chips` | 0.23 | 0.00 | 0.78 / 0.00 |
| `h_chips_mean` | 0.21 | 0.00 | 0.64 / 0.00 |
| `h_chips_max` | 0.21 | 0.00 | 0.75 / 0.00 |
| `c_mult` | 0.19 | 0.00 | 0.42 / 0.00 |
| `h_fires_straight_flush` | 0.37 | 0.18 | 1.00 / 1.00 |
| `h_fires_full_house` | 0.40 | 0.24 | 1.00 / 1.00 |
| `h_fires_pair` | 0.31 | 0.15 | 1.00 / 1.00 |
| `h_fires_flush` | 0.31 | 0.15 | 1.00 / 1.00 |

### Dead joker columns (29)

Never non-zero for any of the 150 jokers (kept so the layout does not depend on the roster; `alive_columns()` drops them): `h_creates_high_dollars`, `c_lucky_trigger`, `o_boosts_common`, `o_boosts_rare`, `o_boosts_legendary`, `d_discards_used`, `x_eor_creates`, `x_eor_dollars`, `x_after_destroys_self`, `a_joker_slots`, `a_cons_slots`, `b_dollars`, `b_hand_size`, `p_jokers`, `dc_cons`, `dc_hand_size`, `e_cons`, `e_cards`, `s_dollars`, `s_cons`, `k_skip_tags`, `k_skip_dollars`, `k_pack_dollars`, `k_planet_dollars`, `k_planet_levels`, `k_tarot_cons`, `k_hanged_cards`, `s_use_tarot`, `s_skip_blind`

