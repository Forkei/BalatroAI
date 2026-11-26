# Expert strategy program (ESP)

Written Balatro knowledge plus the engine used as a calculator, playing full runs
with zero training. It is (1) this project's
measure of how far knowledge alone goes, (2) a probe of what the net lacks
(hybrid "net plays, expert decides the shop"), (3) a base policy for search
rollouts. Crate `balatro-expert` (`expert/`), depends only on `../engine`.

## Architecture

```
expert/src
  view/mod.rs   PublicView: the ONLY door to the Game (private field; see fairness)
  view/calc.rs  the engine as a calculator on re-seeded, re-sampled CLONES:
                play_table (exact previews), board_value (macro objective),
                tactician (engine/src/tactics.rs), what-if Edit enum
  params.rs     registry: 65 named f32 with default/range/doc; from_text/from_slice
  reason.rs     Rule ids (one per rule branch) + LossDigest
  act.rs        Act, Legal (mirror of the env masks), decision kinds (bit mask)
  knowledge.rs  written knowledge as CLASSES (150 joker classes, xmult / flat score kind,
                decay life, shop-state-flattered jokers, voucher tiers, tags, packs, boss pace)
  economy.rs    reserve / horizon / adequacy (boss-aware variant behind BossPace / BossHands, off)
  jokerval.rs   value = DollarPerLn*d(board value) + unseen(class)   (shop, packs, swaps)
  blind.rs      select / skip for a tag (all 24 are modelled by the engine and priced)
  play.rs       HandPlayer trait + ExpertHandPlayer (sure clear -> tactician -> best preview)
  shop.rs       buy / sell / swap / reroll / voucher / pack / leave, joker seating
  packs.rs      which card of an open pack
  cons.rs       consumable plans and targeting (planets, Hermit, Death, enhancers ...)
  expert.rs     Expert: dispatch by state + per-game memory
  rule_tests.rs unit tests of the rules from constructed states
engine-py/src/expert_py.rs   BalatroVecEnv.expert_actions / expert_take_records / bank
engine-py/python/expert_eval.py   CPU-only panel driver (no torch), evalkit-format rows
engine-py/examples/esp_panel.rs   same games without Python (tuning), same core
engine-py/tests/expert_tests.rs   legality, determinize invariance, kinds
```

Decision flow per state: BlindSelect -> `blind::decide` (skip only for a tag worth
more than payout + shop visit + margin, with a board that can beat the ante; all 24
tags are modelled by the engine and priced, the 16 non-money ones never clear the bar);
SelectingHand -> held consumables on the hand, else `HandPlayer::choose`
(`BossLeafSell` -> `PlaySureClear` -> tactician -> best preview); Shop -> `shop::decide`
(one action per call: committed swap, use consumables, sell weak, best-surplus
buy, reroll, seat jokers, leave); PackOpen -> `packs::decide`; RoundEval -> cash out.

Joker value: the engine computes the weighted mean ln-score of reference hands
built from the PUBLIC deck (every hand type the deck can form, with its real
enhancements/editions, weighted by plays so far + prior), under the best joker
order, with and without the card; `knowledge.rs` adds what that cannot see
(income, growth, hand size/discards, saves, destructive jokers) as classes whose
magnitudes are parameters. Stickers: eternal = `EternalPenalty` (permanent slot),
perishable keeps `PerishFrac`, rental pays `RentalDollars` per round over the horizon.
Since v1 the calculator part is also corrected for what the shop-state number gets
wrong (`jokerval::calc_factor`): flat +chips / +mult jokers fade `FlatFade` per ante
(the requirement grows ~x2.5 an ante, a flat +4 mult does not keep up), xmult jokers
get `XmultBonus`, decaying jokers (Ice Cream, Popcorn, Seltzer, Ramen, Gros Michel)
count only the rounds they last, Banner / Blue Joker (scored with every discard left
and the full deck) are cut to `ShopStateFrac`.

## Measured (v3, round 2; same engine build as v1 / v2)

v3 = v2 + planets priced like the permanent board power they are, and no ante-back
vouchers: (1) `PlanetAnteGain` 1: a planet's dollars per ln-gain grow with the ante
exactly as a joker's do (`CalcAnteGain`); v2 priced every level at the ante-1 rate,
so from ante 3 on the shop preferred a joker swap to a level; (2) `PlanetMinGain`
0 (was 1): a shop planet is bought as soon as its value beats its price;
(3) `GlyphValue` 5: Hieroglyph / Petroglyph (-1 ante for one hand / one discard in
every remaining round) fall below their $10 price. Shop planet buys went from 1.9
to 4.7 per game; the main hand's level at ante 8 start from 6.7 to 7.1 in wins.

How it was found: `CelestialCalc` (price a Celestial pack at the exact expected
value of its pick over the pool it can show) cut planet picks from 9.1 to 5.1 per
game and lost **-0.031 +/- 0.019**: planets are worth more than the ln-gain the
calculator gives them, so the next arms raised their price instead.

TUNE A/Bs (ESP00000-01999, paired vs v2 = 0.2795):

| change | d win | kept |
|---|---|---|
| RerollBoardLimit 1.0 (reroll less; was 1.6) | **-0.036 +/- 0.017** | no: rerolls pay |
| RerollBoardLimit 2.5 (reroll more) | -0.017 +/- 0.016 | no |
| CelestialCalc 1 (computed pack value) | **-0.031 +/- 0.019** | no (knob kept, off) |
| CelestialCalc 2 | -0.009 +/- 0.017 | no |
| PlanetAnteGain 1 | +0.005 +/- 0.014 | yes |
| PlanetAnteGain 1 + PackCelestial 12 | +0.004 +/- 0.018 | no |
| PlanetAnteGain 1 + PlanetMinGain 0 | +0.012 +/- 0.016 | yes |
| ... + PlanetFocus 2 | +0.010 +/- 0.016 | no |
| SuitTarot 0 (never use Star / Moon / Sun / World) | **-0.012 +/- 0.009** | no: suit tarots help (knob kept, on) |
| GlyphValue 5 (no Hieroglyph / Petroglyph) | +0.005 +/- 0.013 | yes |
| BuffoonFullFrac 0.8 (open Buffoon packs with a full board; was 0.35) | +0.001 +/- 0.017 | no (knob kept at 0.35) |
| PlanetAnteGain 1 + PlanetMinGain 0 + GlyphValue 5 = **v3** | **+0.022 +/- 0.018** (0.3015) | yes |
| v3 + BuffoonFullFrac 0.8 | +0.005 +/- 0.018 vs v3 | no |

HOLD-2000 (ESH00000-01999), one look: v3 **0.3250** vs v2 0.2865, paired
**+0.0385 +/- 0.0189** (excludes zero: accepted). The default build plays the same
games as the tested arm (120 of 120). (Per-seed rows are not published.)

SOLVE0000-0999 (report only), v3 paired vs v2: stake 1 **0.310** (+0.026 +/- 0.028,
ante 6.99), stake 3 0.042 (+0.012 +/- 0.012), stake 4 0.034 (-0.004 +/- 0.010),
stake 8 0.000 (ante 3.49, +0.002 +/- 0.033). Speed 0.46-0.59 games/s/core at stake 1
on the shared machine, 0.54-0.69 at stakes 3-4, 1.5 at stake 8.

Loss digest (TUNE v3, 1397 losses): 78% at bosses, 229 at the Big blind; antes 5-8
hold 1186. Killers Vessel 105 (adequacy at death 0.25), Wall 80 (0.49), Water 76,
Needle 70 (1.75, median $24), Fish 62. Median shortfall 0.24; money at death median
$11, >= $50 at death 132 (v2 166). Main hand level at the end 7.6 in wins vs 4.8 in
losses; Flush-main runs now win 19% (v2 16%), Pair 34%. Boards at death are still
flat (abstract, misprint, supernova, photograph, loyalty card, banner).

## Measured (v2, round 1; same engine build as v1)

v2 = v1 + two pieces of knowledge: (1) hand size above 8 is a handicap in this env
(plays / discards name only the first 8 slots, the hand is sorted high to low), so
Paint Brush / Palette are tier 3 and Juggler / Troubadour / Turtle Bean have negative
utility; (2) `VoucherTier1` 14 (was 10 = the $10 price, so v1 never bought a tier-1
voucher: at ante 8 v1 held 0.8 vouchers, all Grabber or Hieroglyph; v2 holds ~3.5).
The first came out of the second: with tier-1 vouchers at 14 and no hand-size
knowledge, TUNE fell -0.034 +/- 0.020; games holding Paint Brush won 9.1 points less
than the same seeds without it and slot-cap fallbacks rose from 637 to 6008.

TUNE A/Bs (ESP00000-01999, paired vs v1 = 0.2650):

| change | d win | kept |
|---|---|---|
| PlanetFocus 3 (was 1) | +0.007 +/- 0.011 | no (on top of v2: -0.003 +/- 0.012) |
| ScaleLv x2 (6 / 14 / 28) | +0.003 +/- 0.012 | no |
| CalcAnteGain 0.6 (was 0.35) | -0.009 +/- 0.015 | no |
| DollarPerLn 80 (was 55) | -0.012 +/- 0.018 | no |
| ReservePerAnte 2.5 (was 5) | **-0.029 +/- 0.016** | no: interest money matters |
| ReservePerAnte 7.5 | +0.000 +/- 0.014 | no |
| RichReroll 25 (reroll idle money) | -0.013 +/- 0.017 | no |
| skip more (SkipMargin 2, SkipShopValue 6) | +0.002 +/- 0.009 | no |
| KWorlds 4 (was 8): 0.96 vs 0.65 games/s/core | **-0.037 +/- 0.019** | no |
| VoucherTier1 14 without the hand-size knowledge | **-0.034 +/- 0.020** | no |
| hand-size knowledge alone | -0.001 +/- 0.004 (1890 identical) | yes |
| hand-size knowledge + VoucherTier1 14 = **v2** | +0.015 +/- 0.019 (0.2795) | yes |
| v2 + PlanetFocus 3 + PackArcana 3 (never open Arcana) | **-0.057 +/- 0.020** vs v2 | no: tarots matter |
| v2 + PackArcana 7 | -0.001 +/- 0.017 vs v2 | no |
| v2 + PackCelestial 10 | +0.001 +/- 0.016 vs v2 | no |
| v2 with VoucherTier1 18, VoucherTier0 22 | **-0.023 +/- 0.013** vs v2 | no |

HOLD-2000 (ESH00000-01999), one look: v2 **0.2865** vs v1 0.2610, paired
**+0.0255 +/- 0.0196** (excludes zero: accepted). Rows in `benchmarks/esp/merged/`
(`esp_v2_*`, TUNE arms `ab_r1_<arm>_*`). `esp_panel --antes` writes an ante-start
snapshot per ante (money, jokers, levels, vouchers) for trajectory comparisons.

SOLVE0000-0999 (report only), v2 paired vs v1: stake 1 **0.284** (+0.012 +/- 0.027),
stake 3 0.030 (-0.004 +/- 0.011), stake 4 0.038 (+0.009 +/- 0.011), stake 8 0.000
(-0.001 +/- 0.002). Mean final ante is not comparable to v1 any more: Hieroglyph
(bought more often now that money goes to vouchers) sets the ante back by one.
Speed 0.5-0.6 games/s/core at stake 1 on the shared machine (v1 0.6-0.65 in the same
session: Overstock adds offers to value), 0.72-0.75 at stakes 3-4, 1.5 at stake 8.

Loss digest (TUNE v2, 1441 losses; HOLD and SOLVE agree): 76% at bosses, 259 at the
Big blind; antes 5-8 hold 1209. Killers Vessel 114 (adequacy at death 0.25), Wall 99
(0.45), Water 96, Needle 57 (1.48, median $22). Median shortfall 0.24; adequacy at
death 0.75. Money at death median $11 (v1 $14); >= $50 at death 166 (v1 228). Main
hand level at the end 7.5 in wins vs 4.8 in losses; at ante 8 start the main hand is
only level 6.5-6.7. Stake 4: 599 of 962 deaths at antes 4-5, 270 at the Big blind,
money median $6: the board does not scale, stickers are not the visible cause.

## Measured (v1, engine merged with local-rnd at d873d6b)

Stake 1, `esp_panel`, paired against v0 (the expert code of 9d0fc83) on the same
engine build; v0 itself on the merged engine: TUNE-2000 0.2215, HOLD-2000 0.2355.
TUNE A/Bs (n = 2000, ESP00000-01999, paired win difference vs v0, 95%):

| change | d win | kept |
|---|---|---|
| wip defaults (boss-aware adequacy + last-hand worlds + 24-tag pricing) | +0.000 +/- 0.014 | split |
| boss-aware adequacy (BossPace 1, BossHands 1) | -0.004 +/- 0.014 (and -0.010 +/- 0.014 on top of v1) | no (off) |
| Needle hands only (BossHands 1) | -0.003 +/- 0.007 | no |
| 24-tag pricing (TagOther 1) | 0 (2000/2000 identical games: no tag beats the skip bar) | yes (no-op) |
| last-hand worlds (KWorldsLast 24) | +0.005 +/- 0.006 | yes |
| planet focus (PlanetFocus 1) | +0.005 +/- 0.010 | yes |
| rich discount (RichDiscount 0.5) | +0.001 +/- 0.008 | no (off) |
| decay life (DecayWeight 1) | +0.002 +/- 0.011 | yes |
| shop-state cut (ShopStateFrac 0.6) | +0.005 +/- 0.010 | yes |
| xmult bonus (XmultBonus 10) | +0.012 +/- 0.012 | yes |
| flat fade (FlatFade 0.1) | +0.026 +/- 0.016 | yes |
| xmult 10 + flat 0.1 | +0.028 +/- 0.018 | yes |
| ... + FlatFade 0.2 instead | -0.013 +/- 0.018 vs the line above | no |
| ... + XmultBonus 20 instead | -0.006 +/- 0.013 vs the line above | no |
| ... + SwapMargin 10 (was 6) | +0.006 +/- 0.013 vs the line above | yes |
| v1 = all kept (the defaults) | **+0.044 +/- 0.020** (0.2650) | |

HOLD-2000 (ESH00000-01999), one look: v1 0.2610 vs v0 0.2355, paired
**+0.0255 +/- 0.0201** (excludes zero: accepted). Rows, digests and boards are in
`benchmarks/esp/merged/` (`ab_<arm>` = the TUNE arms above).

SOLVE0000-0999 (report only, never tuned on), v1: stake 1 **0.272** (ante 6.88;
v0 on the merged engine 0.254, paired +0.018 +/- 0.030), stake 3 0.034 (ante 5.03),
stake 4 0.029 (ante 4.97), stake 8 0.001 (ante 3.60). Against the net (v4a 150M rows,
`benchmarks/baselines/v4a/`, condition differs: the ESP uses the env's auto_order):
stake 1 -0.430 +/- 0.036, stake 3 -0.204 +/- 0.027, stake 4 -0.058 +/- 0.020.
Speed 0.6 games/s/core at stakes 1-4 (machine shared; tactician ~1.2 s and
board_value ~0.37 s per game), 1.4 at stake 8.

Loss digest (SOLVE s1, 728 losses): 77% at bosses, 129 at the Big blind; deaths at
antes 5-8 = 634. Top killers Vessel 46, Wall 45, Needle 42 (adequacy at death 0.30 /
0.51 / 1.80), Eye 38. Median shortfall 0.23 of the requirement (389 within 25%).
Deaths with discards left fell from 39% (v0) to 19%. End boards (HOLD, wins vs all):
xmult and copy jokers win 45-70% when held at the end (Cavendish, Baseball,
Constellation, Blueprint, Blackboard, Card Sharp), flat +mult 1-8% (Joker, Walkie
Talkie, Even Steven, Wrathful, Jolly); main-hand level at the end 7.3 in wins vs 4.9
in losses; Flush-main runs win 9%, Pair / High Card / Two Pair 27-30%.

## Fairness contract

The ESP may use what a player can see or look up in the UI: hand (face-down cards
show a back), jokers, consumables, shop, vouchers, money, the blind and its
requirement, the boss once the blind-select screen shows it, tags offered,
hands/discards left, hand levels, the multiset of cards left in the deck, the
discard pile, and the exact score preview. It must not read draw order, RNG
state, face-down identities, or future shops/packs/tags/bosses.

Enforced structurally: `PublicView` holds `&Game` in a private field, visible only
in `view/` (child module `calc` is the only code that clones the game; it
re-seeds every clone's RNG from `calc::public_seed` = public counters and
re-samples unseen cards from the public pool in canonical order via
`tactics::sample_world`). Accessors mask face-down cards, return multisets in
canonical order, and hide the next ante's boss / skip tags / shop voucher in the
post-boss window (`blind_requirements().boss_known`). Tests
(`engine-py/tests/expert_tests.rs::decisions_do_not_depend_on_hidden_information`):
a fresh expert's (action, rule, note) is identical after `Game::determinize(seed)`
(3 seeds) and after overwriting draw order / next boss / skip tags / voucher, on
2074 states of real play (8296 comparisons, 41 states with face-down cards, 274 in
the post-boss window), with a negative control (the raw-game best preview changes
in 93 comparisons, so the test would catch a leaky rule).

## Running

```bash
# build + tests (from expert/ and engine-py/; engine-py needs PYO3_PYTHON=<miniconda python>, miniconda on PATH)
cargo test --release -j 6 -- --test-threads=6
# pure-Rust panel (tuning path; identical games to Python, checked on 20 seeds)
cargo run --release --example esp_panel -- --panel SOLVE --n 1000 --stake 1 --threads 6 \
    --out rows.csv --digests digests.txt [--params file] [--auto-order 1] [--rules 1] [--boards b.txt] [--antes a.txt]
# A/B: --params takes `Name = value` lines (unlisted names keep the defaults); an
# illegal expert action is printed to stderr as `ILLEGAL seed step state: act [reason]`
# Python (CPU only, own venv: python -m venv .venv-esp; uv pip install numpy; maturin develop --release)
python python/expert_eval.py --panel SOLVE --n 1000 --stake 1 --out rows.csv \
    --compare ../benchmarks/baselines/run6c_white_s1_random_greedy_envv4_SOLVE0000-0999.csv
python python/expert_eval.py --panel ESP --n 20 --check-rust rust_rows.csv
# hybrid: vec.expert_actions(params=None, kinds=["shop"]) -> a_type/a_sub/a_ptr/a_tgt/a_ntgt
#   + answered/rule/illegal arrays; lanes with answered == 0 keep the net's action.
```

Panels: TUNE `ESP00000..` (`ESP{:05}`), HOLD `ESH{:05}` (acceptance only),
headline `SOLVE{:04}` (report, never tune). Conditions equal the net's evaluation:
obs_version 4, unlock_mode random, Red deck. The ESP seats its jokers through the
env's own `auto_order` (the engine macro; measured -0.004 for the net); with
`auto_order` off it moves jokers itself (kind `order`, subject to the move budget).

Env limit worth knowing: the env names plays/discards only within the first 8 hand
slots (218 static subsets) and the hand is sorted high to low, so hand size above 8
only improves which 8 cards you see (a discard naming slot >= 8 is trimmed, a play
naming one falls back to the best 8-slot play).

## How to add a rule

1. Add an id to `rules!` in `reason.rs` (doc = the human rationale in one line).
2. Write the rule as a small function in the module that owns the decision; its doc
   comment states the rationale and the source; read the game only through
   `cx.v` (`PublicView`) and the legality mask `cx.legal`; return `Out::with(act, Rule::X, note)`.
3. Any new magnitude is a `P::` parameter in `params.rs` (name, default, range, doc),
   not a literal. A new joker/voucher/tag class goes in `knowledge.rs` (class, not magnitude).
4. Add a unit test in `rule_tests.rs` (or the module's `tests`) built from a constructed
   state; run `cargo test --release` in `expert/` and `engine-py/` (the fairness and
   legality tests then cover the new rule automatically; if the rule needs raw engine
   data, add a masked accessor to `view/mod.rs` or a calculator to `view/calc.rs`, never a `&Game`).
5. Measure on TUNE with `esp_panel`, accept only on HOLD (paired difference excluding zero).
