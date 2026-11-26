# Literature and prior art for the four open problems (2026-11-24)

Synthesis of six literature scouts (deck-builder agents; rewards; diversity; curricula and start
states; planning; strong human play), read against this repository: the development log
sections 12, 18, 20, 25-27, `docs/V6A_FINGERPRINT.md`, `docs/SHOP_ORACLE.md`,
`docs/FROMSCRATCH_BRIDGE_DESIGN.md` section 11, the reward code (`engine-py/src/core.rs`,
`RewardConfig` and `EnvCore::step`) and the trainer (`engine-py/python/train_v3.py`). No GPU was used.

**The four problems.** (1) Every net converges to one build: Pair hands, levelled, with jokers that
Pairs feed. (2) Under "win, then depth" pay (`v6a`, 11.5% at Gold) the net gives up runs it rates as
lost: it sells its jokers and dies early, because a losing run pays nothing. (3) After the win, in
endless play, there is a wall at ante 11-12 that the levelled-Pair build cannot pass. (4) The net
needs millions of games; humans need far fewer.

**What is new against the earlier surveys** (`docs/research/01-03`, July 2026). Those recommended a
reverse ante curriculum (Florensa 2017), AlphaZero / Stochastic MuZero search on the simulator,
a reward shaped on objective progress, and the BalatRobot split (solver for hands, learner for shops).
The lab has since tried most of that, and several parts are recorded dead ends. New in this note:
the first peer-reviewed Balatro RL paper and a public Balatro agent at about this project's level; a
Slay the Spire 2 paper (Nov 2026) with the closest setup to this project (PPO, no search, a replayable
exact simulator, restarts chosen by where runs are lost); the Go programs' answer to playing on when
behind (score heads); lexicographic RL; learnability-scored curricula (SFL); masked-prefix
on-policy RL from one's own successes (PrefixRL, POPE); strategy-conditioned policies
(AlphaStar's z) and what happened without them (TStarBot-X); the on-policy plasticity studies; and a
human recipe for naneinf that matches this project's own frontier result.

Source tags in square brackets point to the list at the end. "Scout read" means a scout opened the
page in this round; claims the scouts saw only as search snippets are marked *unverified* and are
not used as evidence.

---

## 1. What the literature says about each problem

### 1.1 One strategy

The symptom is common and documented. A Dominion RL baseline never played the Village/Smithy engine
and lost to it 418 to 558 over 1,000 games; the authors think it never explored that combination
[DOM]. A public Balatro PPO project went through six reward retunings and stayed on one joker
combination; a 5.5x larger net reproduced the plateau [BRL]. A small-compute AlphaStar replication
(TStarBot-X) saw its main agent settle on one of two openings within days although it trained in a
league with exploiters [TSB]. The EXAG 2026 Balatro paper's shop policy collapsed to "reroll
forever" or "leave at once" without an entropy schedule [EXAG].

What has worked, outside deck-builders: conditioning the policy on a strategy variable and paying a
pseudo-reward for following it. AlphaStar sampled a statistic z (build order and unit counts) from
human games, fed it to the net, paid for matching it in a quarter of games, and kept a KL term to a
supervised policy throughout [AS]. TStarBot-X only widened its league after it seeded exploiters from
strategy-specific supervised models [TSB]. Trajectory-level novelty with a quality floor (RSPO: pay
the task reward only on runs unlike earlier policies' runs; DOMiNO: maximise distance to the nearest
other policy subject to reaching 90% of the best return) finds several distinct good strategies in
SMAC, MuJoCo and DM Control [RSPO, DOMINO]. Reward randomisation finds strategies plain policy
gradient misses, with a proof only for a 2x2 game [RPG].

Limits. None of these was shown in a deck-builder, and no source reports fixing strategy collapse in
one. A strategy input can be ignored: in the Slay the Spire 2 agent, switching the difficulty input
from the hardest to the easiest level changed only 5.9% of greedy actions (15% in shops), although
its win-probability head moved from 0.16 to 0.80 [STS2]. No source shows that more builds raise the
win rate; diversity methods report a small cost on single-mode tasks [DVD]. Plasticity loss is real
in PPO [DOHARE, JA], but this project's from-scratch nets (`f0`, `f1`, `v5a`) converge to the same Pair
build as the warm ones (log 25), so plasticity cannot be what creates the single build; at most it
slows uptake on warm restarts.

### 1.2 Giving up lost runs under outcome-only pay

No source documents this failure and a fix for it; the curricula scout searched for one
specifically. The nearest evidence comes from Go. KataGo trains score and ownership heads next to
the win/loss value (about 1.65x faster training, the two removed together in one ablation) and adds a
small score term to the search utility; its README claims this gives strong play when far behind and
less slack play when ahead (a project claim, no ablation) [KATA]. The reverse mistake is also on
record: a 9x9 Go net trained on score difference alone ended about 1,500 Elo below the win/loss net;
the paper argues an outcome-optimal player should seek MORE variance when losing, which a
score-maximiser does not [SCORE]. So the secondary signal must stay a tie-breaker. Lexicographic RL
gives the formal recipe for a PPO tie-breaker: optimise the second objective only within a tolerance
of the first, with Lagrange multipliers instead of a fixed weight [LEX]. The Hearthstone Battlegrounds
agent, the one large PPO success in a shop-driven game, is paid only at the end of a game, but with
a graded outcome (placement 1 to 8), so a game that is not won still has a gradient [HSBG].

Two consequences for this project. First (my inference from the code, testable): with `gamma` 0.999,
`gae_lambda` 0.95 and win-only pay, every action in a state the critic rates at about zero has an
advantage of about zero, and the one term left in the loss is the entropy bonus (0.01), which pushes
the policy toward uniform over the legal actions, selling included. The sell-outs need no motive;
they are what an untrained corner of the policy does. Second, potential-based shaping with the
win-probability head as the potential cannot fix this: it leaves the set of optimal policies
unchanged by construction, and in a lost state the potential is about zero, so it adds about zero.

The STS2 agent trains on a shaped reward that includes a death penalty and per-floor pay, and
carries win-probability, floors-remaining and combat-HP heads; whether that matters was not tested
[STS2]. With group-relative outcome pay, a group with no success gives no gradient at all [CANOPY,
abstract only].

### 1.3 The wall in endless play

The requirements past ante 8 grow faster than exponentially (ante 11: 7.2M, ante 12: 3e8, ante 16:
8.6e20, ante 39 overflows) [WIKI-BA]; the engine matches this table to ante 39 (log 10). Experienced
players say flat +chips / +mult and a high hand level stop working near ante 12, and what works is
repeated multiplication: Baron and Mime with copiers over many held Steel Kings, Perkeo with Negative
consumables, glass cards with Idol or Triboulet [STEAM, WIKI-NAN]. The community naneinf guide asks
for about 44 held Red Seal Steel Kings on Plasma with four copiers (88 on a normal deck), a deck of
at least 64 cards, hand size about 9, and Baron no earlier than ante 14 [WIKI-GUIDE]. That matches
this project's own frontier result (`docs/NANEINF_FRONTIER.md`, correction at its top) found independently.
The guide's build starts at antes 8-14 and needs a large deck of Kings, the opposite of the thin
levelled-Pair deck.

What the RL literature offers: (a) when only the best run counts, train on the top few percent of
samples: the risk-seeking policy gradient raised recovery from 46.7% to 83.6% in symbolic regression,
but it was never tested in a sequential, state-conditioned PPO [RSPG]; a cheaper cousin pays for
beating one's own recent percentile [RR], which gets noisy when instance difficulty varies widely.
(b) Concentrate experience at the hard part by starting episodes there: from a sliding window along
one demonstration (Montezuma 74,500 from one demo, at 50B frames) [SC]; from the end of a
demonstration backwards, which beat the demonstrator in Pommerman [BACKPLAY]; from prefixes of one's
own successes with the prefix excluded from the loss, mixed 3:1 with true starts [PREFIX]; from the
learner's own stored states where runs are lost [STS2]. (c) Keep value targets stable across
magnitudes (symlog two-hot critic, percentile return normalisation [DV3]; PopArt, mixed results
[POPART]). Limits: a Craftax curriculum left the deepest achievements at zero in every arm
[CRAFTAX-CUR], and no source reports an RL agent that learned a Balatro scaling build.

### 1.4 Millions of games

`v5a` plus `v6a` is about 800M steps, about 4 million games. The comparable agents are not cheaper:
the STS2 agent used 0.9 to 1.7 billion decisions per character [STS2]; the Battlegrounds agent about
1,900 GPU-hours for its delivered stages [HSBG]. The sample-efficiency literature (EfficientZero V2,
DreamerV3, transformer world models; Craftax-classic at 1M steps) is about learning a model of the
game; this project already has the exact game, so it buys nothing here [EZV2, DV3, TWM]. What does
reduce the steps needed: auxiliary prediction targets (KataGo 1.65x [KATA]); spending episodes where
the outcome is uncertain rather than where it is decided (SFL: buffers chosen by success-rate
variance p(1-p) instead of regret held far more learnable levels [SFL]; PLR [PLR]); starting from
partial successes (JSRL proves an exponential-to-polynomial reduction with a guide policy [JSRL];
PrefixRL reached the same training reward about 2x faster [PREFIX]). Humans bring prior knowledge
(arithmetic, card text, the wiki's strategy); this project's card-text input made no difference (log 25).
No source shows a from-scratch RL agent reaching expert level in thousands of games in a game like
this. The honest target is fewer wasted steps, not a human game count.

---

## 2. Candidate experiments for this codebase, most valuable first

Not re-proposed (screen 1, running, log 27.2): `sM` plain continuation, `sD` 15-deck mix, `sB` early
switch to the new reward, `sW` win-only, `sG` 40% Gold, `sE` depth pay x4, `sT` blind pay at 1/15 as
a tie-breaker. Already queued by this project for screen 2: a graded pay at the post-win wall, starts from
post-win boards, a goal-horizon mix. Rows 1 and 3 below are concrete forms of two of those.

Costs: engineering hours for code plus tests; GPU in environment steps (150M steps is about 4-5 hours
on one consumer GPU). Every arm starts from `v6a` 200M
(or from the screen-1 winner) with the `sM` recipe unless said, is read at 50 / 100 / 150M on the
standard SOLVE panel (White and Black 1,000, Gold 4,000 seeds) paired with the control at equal
steps, and is fingerprinted with `fingerprint5.py --analyse`.

**Before any arm (CPU only, about 4 hours): four diagnostics on `v6a` 200M**, through
`fingerprint5.py` or a sibling script. (a) Calibration of the value head against outcomes at Gold
(the bins every P(win)-based choice below relies on). (b) Policy entropy and the probability mass on
`sell` by value bin: if both rise as the value falls to zero, the entropy-only explanation of 1.2 holds.
(c) Input-flip sensitivity: share of greedy actions (all, and shop only) that change when only the
stake columns or only the goal columns are flipped (the STS2 test; it says whether a conditioning
input, row 5, can be expected to be read). (d) Build-level entropy: entropy of the first shop decision
of each ante, and dead-unit share / effective rank of the trunk [ENTROPY, DOHARE, JA].

| # | idea | source | symptom | what is built, which flags (files) | cost | success | main risk |
|---|---|---|---|---|---|---|---|
| 1 | **Restarts from the net's own saved states, chosen by learnability**: a "wall" pool (first shop decision at ante >= 9 after the win) and a "mid" pool (first shop decision at antes 3-7 before the win, stakes 6-8); 50% of resets restore a pooled state into a fresh fair world; states sampled by p(1-p) of their own restart outcomes plus staleness | [STS2] restarts; [SFL] scoring; [SC], [BACKPLAY], [PREFIX] mixing with true starts; [PLR] staleness | endless wall (wall met in most restarts, not 4% of games); late-run failure at Gold; also gives the wall states the diversity pressure Pair cannot meet | `train_v3.py`: a `RestartPool` class (handles from `vec.snapshot`, outcome counts, sampling), restore after `take_finished` with `vec.restore(lanes, handles, world_seeds)` (never exact restore: fair worlds stop seed memorisation [BRL] and the perfect-information retry gap this project measured in `FROMSCRATCH_BRIDGE_DESIGN.md` 11k), restart episodes kept out of `EpisodeStats`, `SeedPool` and eval; flags `--restart-prob`, `--restart-pools`, `--restart-capture`, `--restart-pool-size`. No engine change (`whatif.rs` has snapshot / restore / world). Test: a restored lane's later rows are bit-identical to a direct `restore` call with the same world seed; eval never restores | 10-14 h; 150M steps | White played on after the win: ante 12 reached in >= 12% of games (4.2% for `v6a`) with Gold not more than 1 point below `sM`; or Gold >= `sM` + 1 point with the paired interval above 0. Fingerprint: share of deep plays that are not Pair, copier / retrigger / held-card jokers held at ante >= 10 | the wall pool holds Pair boards, so restarts may teach "more Pair"; STS2's gain was +3.6 points on one character and about 0 with sign flips on another; PPO does not correct for the shifted start distribution |
| 2 | **Seed replay chosen by learnability, not by loss.** Today 30% of resets (`--curr-prob 0.3`) replay seeds the net LOST at ante < 8. Under win-only pay most of those are hopeless for the current policy and give zero-advantage episodes, the zone where give-up grows | [SFL] (loss/regret buffers fill with unlearnable or mastered levels; p(1-p) fixes it); [PLR] | wasted steps; giving up | arm `cP0`: `sM` plus `--curr-prob 0` (flag only). Arm `cL`: `SeedPool` in `train_v3.py` keeps per-seed (replays, wins) and serves seeds by p(1-p) (duplicated in the list passed to `vec.set_curriculum`), new seeds enter after one loss or win | 0 h / 3 h; 150M steps each | Gold at equal steps >= `sM`; share of training episodes with a non-zero return rises | at the high stakes few seeds have p far from 0, so the pool may be small; replaying one seed's opening many times could over-fit openings (watch Gold on held-out SOLVE seeds) |
| 3 | **Secondary objective for lost and won positions: a capped margin tie-breaker** instead of survival pay. On every cleared blind pay `c * clamp(log10(round chips / blind chips), 0, 1)` (up to c for a 10x over-score), before and after the win, nothing on a loss; c = 0.01 so a full pre-win run can earn at most 0.24 against 1.0 for the win (the same budget as `sT`). It pays for build strength relative to the requirement, not for staying alive, so it stays graded at the wall and still separates "built" from "sold out" in a lost run. If it or `sT` costs Gold, upgrade the fixed c to a constraint: halve c whenever the training Gold win rate drops more than 1 point below the control's (a crude form of the lexicographic tolerance) | [KATA] score as secondary; [SCORE] why it must stay secondary; [LEX] tolerance form; [HSBG] graded terminal outcome | giving up; graded signal at the wall | `RewardConfig::margin_coef` and the blind-clear branch of `EnvCore::step` (`engine-py/src/core.rs`), config key `reward_margin_coef` in `lib.rs::parse_config`; test file `engine-py/tests/margin_reward.rs` (default bit-identical, golden digests unchanged; cap; inf / NaN round chips pay the cap or nothing, never NaN) | 3 h; 150M steps | against `sM` and `sT`: sell-outs in early losses (22% for `v6a`) and in losses at ante >= 9 (40%) at least halved; Gold not below `sM`; White ante-12 share up | over-scoring early blinds at the cost of economy (a reward hack in the [MOTIF] sense); a tie-breaker that is too strong brings back near-win play (the old reward's failure) |
| 4 | **Auxiliary prediction heads**: P(win) (sigmoid, gamma 1), antes still to come (TD on +1 per ante), log10 of the best round score over the next requirement. Targets are lambda-returns on their own reward streams, like the value, so they work with 128-step rollouts. They do not change the reward; they give the trunk a gradient in lost runs and give a calibrated P(win) for rows 1-2 | [KATA] 1.65x; [STS2] four heads; [SC]/[DV3] for the scale | sample efficiency; giving up (representation only) | `policy.py` (heads beside `value_head`), `graph_update.py` (loss terms, weight about 0.1 each), `train_v3.py` (per-step aux streams from the packed arrays: ante, goal reached, round chips / requirement; if not exported, add them to the vec env's info arrays in `vecenv.rs`) | 6-10 h; ride on any arm, or 150M alone | at equal steps a higher Gold curve than its control; heads calibrated on held-out games | auxiliary losses competing with the policy for capacity; one more confound if bundled into another arm |
| 5 | **Several builds in one net: a build-target input z with a small pseudo-reward** (AlphaStar's z). z is a target hand type (Pair, Two Pair, Three / Four of a Kind, Straight, Flush, Full House, High Card) or "none", drawn per episode from the seed hash with its own salt (the `goal_ante_mix` mechanism), shown as new global columns (zero-initialised for the warm start, as `v5w` did). In 25% of episodes z is "active": each cleared blind pays 0.005 x the share of that round's plays of type z; in at least 10% z is "none". Evaluate with z = none and with each z forced; at test time z can also be chosen by the value head at ante 1 | [AS]; [TSB]; [DOMINO] (keep quality: drop a z whose Gold win stays under 0.6 of the free net's); [STS2] warning that inputs get ignored | one build; "adapt / change goals"; decks where Pair is weak | env key `build_target_mix` and the pay in `core.rs`; obs columns in `obs_r5.rs`; policy input in `policy.py`; flip-test probe; per-deck panel `training/cloud/deck_panel.sh`. Run only if `sD` (screen 1) leaves the build unchanged on Checkered, Abandoned and Plasma | 12-20 h; 200M steps | flipping z changes >= 15% of greedy shop actions (STS2 saw 15% for an input it largely ignored); at least four z values each win >= 0.6 of the free net's Gold rate; the free net not below control | the net ignores z; the pseudo-pay is farmed by playing junk hands of type z; non-Pair targets are simply weaker at Gold, so the free net returns to Pair (TStarBot-X) |
| 6 | **The cheapest sound training-time search: group-relative, risk-seeking advantages at saved wall states with common random numbers.** For a share of row-1 wall restarts, restore one snapshot into K = 16 lanes with the SAME world seed; play each to the next new ante's boss or death; the segment's advantage is its rank in the group (top 25% positive, the rest zero or negative) instead of GAE. Same world means the spread comes from the policy's own choices, not luck; ranking pays the best continuation, which is what naneinf needs | [RSPG] top-epsilon; [RR] rank pay; [VINE] Monte Carlo values beat learned critics; [CANOPY] size K so groups contain successes; this project's own fair worlds (`whatif.rs`) | endless wall; naneinf | `train_v3.py`: group bookkeeping on top of row 1, a per-step advantage override for grouped lanes before normalisation; no engine change | 8-12 h after row 1; within row 1's 150M | among groups at the ante-11/12 wall, share with at least one pass rises over training; White ante-12 / 13 shares above row 1 alone | groups where all 16 die give nothing (pick K and the wall depth by measured pass rates); confined to post-win segments, or it may push risk-seeking into Gold play |
| 7 | **Backplay from engine boards toward naneinf.** Start a share of endless episodes from boards on the naneinf path (the guide's checkpoints: ante 14 with Baron and Mime, ante 24 with copiers and many Steel Kings) built by `engine/src/frontier.rs`, with depth pay only; move the start earlier (fewer pieces of the engine owned) only when the pass rate from the current start stops improving; never above 20% of episodes | [BACKPLAY] slow window, demonstrations into another basin; [PREFIX] prefixes from another model work; [SC] | naneinf; the scaling builds nothing teaches | an env hook that starts a run from a constructed `Game` (deck, ante, jokers, hand size, money); the `start_kit` path covers jokers / consumables / vouchers / money but not deck or ante (`engine-py/src/kit.rs`, `engine/src/frontier.rs`) | 14-20 h; 150M steps | the net extends the engine from the ante-14 start to ante 20+ in a measurable share; then any rise in Baron / Mime / copier purchases from true starts | far off-distribution: the net never reaches such boards from a true start, and random-joker practice starts (`v4k`) gave nothing |
| 8 | **Show the net what a human can look up**: log10 of the requirement of the next 1, 2 and 4 antes, and counts of multiplicative sources owned (xMult jokers, retriggers, copiers, held-card effects) | [WIKI-BA] (public table); [STEAM] (players plan by "digits per ante") | endless wall | `obs_r5.rs` (or a revision-6 block), zero-initialised policy weights, golden digests regenerated | 5-8 h; rides on row 1 or 3 | flip test shows the columns are read in post-win shops; depth curve above its control | the net can already infer the curve from the ante column; small effect |
| 9 | **Second look at the shop oracle on `v6a`**, with depth as the outcome, at post-win wall shops and in Gold shops where `v6a` rates the run lost (is "do not sell" better than the net's sell under its own continuation?) | this project's oracle (`docs/SHOP_ORACLE.md`) | giving up; wall | `shop_oracle.py` with `--primary` set to final ante, roots filtered by ante or value | 2 h; about 25 min GPU | a replicated gain whose interval excludes 0 at the wall says one-step improvement exists there under the new reward | at Gold the win outcome stays near zero for every candidate, so only the depth outcome can show anything |
| 10 | **Plasticity remedy for long warm continuations**: LayerNorm in the trunk where missing, L2 pulling toward the initial weights (about 1e-3), Adam beta2 0.99; only if diagnostic (d) shows dead units above 30% or a collapsed rank | [JA] (works on PPO; resets and ReDo failed); [LYLE]; [DOHARE] | warm arms that do not move | `policy.py`, `train_v3.py` optimiser | 3-5 h; 150M | Gold above plain continuation at equal steps | probably not the cause (from-scratch nets converge to Pair too) |
| 11 | **End runs rated hopeless early** (stop at P(win) < 0.5% with a zero terminal value) to stop spending steps there | [LEAST] (abstract only) | wasted steps | trainer-side truncation using row 4's head | 3 h | more Gold steps per hour with no Gold loss | removes every comeback from training; relies on calibration; low priority |

### 2.1 The three to run first, exact shape

**First: `cP0` and `cL` (row 2).** Cheapest and sound, and they decide what the true-start half of
every later arm uses. `cP0` = `training/cloud/run_arm.sh` with the `sM` config plus `--curr-prob 0`,
150M steps from `v6a` 200M. `cL` = the same with `--curr-prob 0.3` and the learnability `SeedPool`
(per-seed counts; weight p(1-p) with p = (wins + 0.5) / (replays + 1); list rebuilt every
`--curr-refresh` 20 updates; capacity 8,000). Read against `sM` at 50 / 100 / 150M: Gold paired,
death-by-ante-3 share, share of training episodes with a non-zero return.

**Second: `rR` (row 1), on whichever seed replay won.** 50% of resets are restarts: 25% from the
wall pool (first decision of a shop, ante >= 9, after the win, any stake) and 25% from the mid pool
(first decision of a shop, antes 3-7, stakes 6-8, before the win). Capture: each rollout step, 1% of
lanes standing at such a decision are snapshotted; pools are FIFO with 4,096 handles each
(`free_snapshots` on eviction; measure the bytes per snapshot first). Success of a restart: wall pool,
the next ante's boss falls; mid pool, the run is won. Sampling weight: rank by p(1-p), p = (s + 1) /
(n + 2), mixed 0.7 / 0.3 with staleness; floor 0.02. Restore always with a fresh world seed. The
other 50% are true starts with the screen's stake mix. 150M steps; read the standard panel, White
played on after the win (ante 11 / 12 / 13 shares), and the fingerprint at ante >= 10.

**Third: `sX` (row 3), shaped by the `sT` result.** `sM` plus `"reward_margin_coef": 0.01`. If `sT`
already halves the sell-outs without a Gold cost, `sX` still asks whether paying in strength rather
than survival goes deeper after the win at the same budget; if `sT` costs Gold, `sX` carries the
halving rule. Row 4's heads are added to whichever of `rR` / `sX` comes second, as their own arm
(`aH`), not bundled.

Next in line: row 6 on top of `rR` (if the wall pool shows pass rates between 5% and 60%), row 5 if
`sD` leaves the build unchanged, row 7 as the long shot for naneinf.

---

## 3. What others tried that did not work, and what that means here

- **Bigger networks**: a 13.6M Balatro net reproduced the plateau [BRL]; a 98.9M NetHack model did
  worse than a 50.8M one [NLE-HARD]; a Gin Rummy study found capacity did little [GIN, abstract only].
  Matches this project. No second look.
- **Distilling search into the policy**: STS2's boss-fight distillation lost 29 to 55 wins pooled
  (p = .006) [STS2]; six attempts failed in a Slay the Spire non-combat agent, blamed on the teacher
  seeing the future draw order [STSRL]. Matches this project's AlphaZero-distillation dead end
  (`docs/BATCHED_MCTS.md`). No second look.
- **Behaviour cloning of found solutions**: SFT on oracle solutions dropped a hard-set pass rate
  from 13.6% to 2.0% [POPE]; SFT collapsed entropy [PREFIX]; GAIL never got a reward [PPOD]; BC of a
  scripted expert plus RL stayed about 5x below the expert in NetHack [NLE-HARD]. Go-Explore itself
  never used plain BC: its second stage is RL from start states along the found trajectories [GE].
  **This is the dead end that deserves a second look, in a different form.** This project's Go-Explore + BC
  (`FROMSCRATCH_BRIDGE_DESIGN.md` 11i-11l) found wins and could not distil them; the literature's
  answer is to keep the RL and only change where episodes start (row 1). This project's own 11k finding
  (Go-Explore's 17.5% came from retrying the true future) is why row 1 restores into fresh fair worlds.
- **Decision-time search on a strong policy**: Hanabi gained 24.08 to 24.61 of 25 [SPARTA]; the STS2
  agent equals a tree-search agent at A0, trails it by 5-8 points from A4 up (8.05% against 8.8% at
  A10), and the gap is in exact combat sequencing, not in run-level decisions [STS2]; Stochastic MuZero's edge fades as randomness grows [LZ];
  larger search budgets did not help hard exploration [LZ]. Balatro's in-round play is already
  near exact here, so no second look at decision-time search.
- **One-step shop lookahead**: Gumbel's improvement guarantee holds only when Q is accurate [GUMBEL].
  The lab measured the honest version (128 fair worlds per first action, common random numbers): zero
  replicated gain at White, Black and Gold, true spread of candidate effects 0.019 in P(win) at Gold
  (log 12.3, 12.10). The new reward does not change that measurement (it already scored P(win)); the
  net changed, and the depth outcome is new, so row 9 re-reads it cheaply. Not as a planner.
- **Hand-written rules on top of a learner**: TStarBot-X's rule-guided policy search gave small
  gains [TSB]; this project's written shop rules were worse (log 26.6). No second look.
- **Reward retuning that keeps the structure**: six retunings, same build [BRL]; shaped rewards drift
  from the true objective [ACTGUIDE, abstract only]; this project's `v4d` (progress x0.25) did nothing,
  while removing the progress pay worked (log 26.5). Changing the ordering of outcomes matters;
  rescaling does not.
- **Composed rewards that get hacked**: a learned intrinsic reward plus the task reward produced an
  exploit neither produced alone [MOTIF]; the Balatro project's extra-lives rule was farmed [BRL]; a
  search over copied Battlegrounds games gained 23.6 points only because the copy kept the random state
  [HSBG]. Any new pay term (rows 3, 5) needs a check of what the net does in its first shops.
- **Curricula that over-sample mastered or hopeless levels**: PLR and ACCEL buffers fill with levels
  of success 0.84-0.97 [SFL]; score-only or staleness-only replay was worse than uniform [PLR];
  mixing easy problems stalled hard ones [POPE]; long adaptive curricula degrade the learner (value
  ordering, weight growth) [STABLE, abstract only]. This is the reason for row 2.
- **Restart curricula**: small and inconsistent gains (+3.6 points on one STS2 character, about 0
  with sign flips on another; a gain that did not replicate on new seeds; second-boss practice made one
  character worse) [STS2]; the Salimans-Chen schedule needed 128 GPUs and failed on two games [SC];
  advancing a backplay window too fast hurt [BACKPLAY]. Expect a modest effect at Gold from row 1;
  the larger change is the share of experience at the wall.
- **Plasticity remedies on PPO**: resetting the last layer, CReLU, plasticity injection and ReDo failed
  or hurt [JA]; resets need a replay buffer PPO does not have [PRIMACY]. Only row 10's combination, and
  only after the diagnostic.
- **Practice starts with strong items** (this project's `v4k`): random jokers at ante 1, sold at once,
  no gain. Under the new reward this would be no different; what differs in row 1 is that the states
  come from the net's own runs, sit where its outcome is uncertain, and are re-sampled into fair worlds.
- **Card-text inputs** (lab, null warm and fresh): nothing in the literature argues for a second look.

---

## 4. What strong human play implies

The human evidence is guides, a wiki and forum threads; no source gives a reliable human win rate at
Gold (the scouts found only unverified claims), so "humans win far more" is the maintainers' observation,
not a measured number here.

**What to pay for.** Humans play Gold as: economy first (reach the $25 interest cap by ante 2-3,
rarely skip blinds, skip only for Investment / Coupon / Voucher-type tags), commit to one simple hand
type around ante 4 (Pair or High Card is the most repeated advice for high stakes, so the net's Pair
line is a standard human line, not an artefact), and have 2-3 xMult jokers running by antes 4-5
[GUIDE-MAN, GUIDE-SW, GUIDE-HUB, STEAM-HS]. Humans sell late, and only to buy a multiplier
[GUIDE-HUB]. Endless is a different game: flat pay and a levelled hand stop working near ante 12, and
the engines are built from antes 8-14 on, with a deck of 64+ cards [WIKI-GUIDE, STEAM]. So:

- Keep the win as the objective and depth after it; do not pay for survival (the old reward's
  near-win trap) [SCORE, BRL, log 26].
- If anything is paid inside a run, pay for strength relative to the requirement (row 3), the
  quantity a human watches ("can this deck score the next blind ten times over"), not for blinds
  cleared.
- The endless engines cost something at the antes where Gold is decided (a large deck hurts a
  Pair line). A human changes objective after the win. So the scaling builds should be trained where
  only depth is at stake (post-win restarts, rows 1, 6, 7, and the goal input of log 18), and the net
  told which objective applies (the goal columns exist; diagnostic (c) checks they are read).

**What to show the net.** Everything below is public to a human:
- the requirement curve of the coming antes (row 8);
- counts of multiplicative sources owned (row 8);
- sticker timers and rental cost per shop item (rounds left on Perishable, running Rental cost): check
  that revision 5 shows these per item; a perishable joker at ante 7 is nearly free, at ante 2 a trap
  [WIKI-ST, GUIDE-SW].

**What to measure, as human benchmarks** (from `fingerprint5.py` rows, no reward change): money at
shop exit at antes 2-5 against $25; xMult jokers held at ante 4-5 against 2-3; skips by tag; rentals
bought before ante 6; every sell followed or not by a purchase in the same shop (a human sell is a
swap; a sell with no purchase in a run the net rates lost is giving up); main-hand changes after ante
3 (pivots; near zero today); on the naneinf path, deck size, Kings and Red Seals held, copier count
by ante in endless runs [WIKI-GUIDE].

---

## 5. Where this note disagrees with the scouts

1. **Monte Carlo shop advantages (VinePPO) and a Gumbel improved shop policy as the lead experiment**
   (reward and planning scouts). The lab already ran the improvement check they propose as step 1:
   the shop oracle, 128 fair worlds per first action with common random numbers, found zero replicated
   gain at every stake, and a true spread of candidate effects of 0.019 in P(win) at Gold. With a
   per-world paired SD of about 0.24 (measured at White, log 12.3), resolving a 0.02 difference takes about 600 worlds per candidate,
   about 0.5M steps per decision; that is not cheap at Gold. Search at training time is worth it only
   where outcomes are graded and spread out (the wall, row 6), or as a re-read under the new net (row 9).
2. **Potential-based shaping on the win-probability head as the fix for giving up** (deck-builders
   scout). It cannot work: it preserves the optimal policies by construction, and in a lost state the
   potential is about zero. With GAE on the same value it mostly duplicates the advantage (the reward
   scout says as much about bootstrapped shaping).
3. **The human-strategy scout's log-score potential at the wall "should give a gradient toward held-card
   engines rather than hand level".** Any term on score capability pays equally for another Pair level;
   it helps credit at the wall, it does not choose the engine. Choosing the engine needs states where
   Pair cannot pass (rows 1, 6, 7).
4. **Sixteen reward-randomised branches then distillation, 1.4B steps** (diversity scout). Distilling
   several builds into one net is a recorded dead end here (archetype-conditioned distillation stayed
   at the floor, `FROMSCRATCH_BRIDGE_DESIGN.md` 11l), and filtering branches at 0.8x of an 11.5% Gold
   rate needs 4,000-game evaluations per branch. Conditioning inside one PPO run (row 5) avoids the
   distillation step.
5. **Plasticity as a top-three experiment** (diversity scout). From-scratch nets reach the same Pair
   build, and `v6a` moved a converged net when the reward changed; plasticity is a diagnostic, not a
   lead.
6. **AnteZero's 12% at Gold as "where plain PPO lands"** (deck-builders scout). It is a self-reported
   README number averaged over 15 decks (3% to 24%), with no step count; it is a reference point, not
   evidence of a ceiling.
7. **"Restarts are different from practice starts, so expect a gain"** (curricula, planning,
   human-strategy scouts). Partly. The lab already replays LOST seeds from the start on 30% of resets,
   which is failure-driven allocation at the seed level; only the mid-run restore is new, and the
   published effect is small and inconsistent. The case for row 1 rests on the wall, where the share of
   experience changes by an order of magnitude, more than on Gold.
8. **Early truncation of hopeless runs as a give-up fix** (planning scout). It removes comebacks from
   training and depends on a calibrated head this project has not checked; it saves steps, it does not teach
   anything.

---

## Sources

Read by a scout this round unless marked. "Abstract only" means the scout read only the abstract or a
summary page.

Deck-builders and games
- [STS2] Chen, Xie. Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven
  Restarts. arXiv 2611.12088, 2026 (HTML read). Preprint, self-reported.
- [EXAG] Periasami, Gupta, Cheng, Rosales. Reinforcement Learning for the Game of Balatro: A Fast
  Simulator and Two-Policy Training Approach. EXAG 2026, arXiv 2610.39049.
- [AZ-README] AnteZero, github.com/namecallfilter/antezero (README, self-reported).
- [BRL] balatro-rl, github.com/taggarttufte/balatro-rl (project log).
- [DOM] Halawi et al. Dominion: A New Frontier for AI Research. arXiv 2405.06846, 2024.
- [HSBG] Ma, Wang. Build, Don't Play ... Hearthstone Battlegrounds. arXiv 2610.33845, 2026 (self-reported ladder results).
- [STSRL] sts-rl-agent model card, huggingface.co/Jialeiv/sts-rl-agent.
- [NHC] Hambro et al. Insights From the NeurIPS 2021 NetHack Challenge, nethackchallenge.com/report.html.
- [NLE-HARD] Piterbarg, Pinto, Fergus. NetHack is Hard to Hack. NeurIPS 2023, arXiv 2305.19240.
- [MOTIF] Klissarov et al. Motif. ICLR 2024, arXiv 2310.00166, and the authors' note on wireheading.
- [GIN] A Gold-Standard Study of What Makes a Lightweight Game-Playing Agent Strong. arXiv 2607.06854 (abstract only).
- Unverified (snippets only, not used above): Gerigk and Engels, Dominion with deep RL, AIIDE 2023;
  press reports of LLM or other Balatro bots winning at Gold; BalatroBench win rates.

Reward and credit
- [KATA] Wu. Accelerating Self-Play Learning in Go. arXiv 1902.10565; KataGo methods notes (GitHub).
- [SCORE] Pasqualini et al. Score vs. Winrate in Score-Based Games. arXiv 2201.13176.
- [LEX] Skalse, Hammond, Griffin, Abate. Lexicographic Multi-Objective RL. IJCAI 2022, arXiv 2212.13769.
- [RSPG] Petersen et al. Deep symbolic regression ... risk-seeking policy gradients. ICLR 2021, arXiv 1912.04871.
- [DV3] Hafner et al. DreamerV3. arXiv 2301.04104.
- [POPART] van Hasselt et al. Learning values across many orders of magnitude. arXiv 1602.07714.
- [RR] Laterre et al. Ranked Reward. arXiv 1807.01672.
- [VINE] Kazemnejad et al. VinePPO. ICML 2025, arXiv 2410.01679 (abstract only).
- [CANOPY] Pu et al. Outcome-Only RL Can Suffice for Long-Horizon Interactive Agents. arXiv 2609.01245 (abstract only).
- [ACTGUIDE] Huang, Ontanon. Action Guidance. arXiv 2010.03956 (abstract only).
- [LEAST] Liu et al. The Courage to Stop. arXiv 2506.13672 (abstract only).
- Unverified: Ng, Harada, Russell 1999 (potential-based shaping; a standard result, cited from memory);
  AlphaStar's UPGO and pseudo-reward details beyond the Methods section.

Diversity and plasticity
- [AS] Vinyals et al. AlphaStar, Nature 2019 (Methods, unformatted PDF).
- [TSB] Han et al. TStarBot-X. arXiv 2011.13729.
- [RSPO] Zhou et al. Reward-Switching Policy Optimization. ICLR 2022, arXiv 2204.02246.
- [RPG] Tang et al. Reward Randomization. ICLR 2021, arXiv 2103.04564.
- [DOMINO] Zahavy et al. DOMiNO. ICLR 2023, arXiv 2205.13521.
- [DVD] Parker-Holder et al. Effective Diversity in Population Based RL. NeurIPS 2020, arXiv 2002.00632.
- [DCRL] Faldor et al. DCRL-MAP-Elites. arXiv 2401.08632. [PPGA] Batra et al. ICLR 2024, arXiv 2305.13795.
- [DOHARE] Dohare et al. Loss of plasticity in deep continual learning. Nature 2024.
- [JA] Juliani, Ash. A Study of Plasticity Loss in On-Policy Deep RL. NeurIPS 2024, arXiv 2405.19153.
- [LYLE] Lyle et al. Disentangling the Causes of Plasticity Loss. arXiv 2402.18762.
- [PRIMACY] Nikishin et al. The Primacy Bias in Deep RL. ICML 2022, arXiv 2205.07802.
- [ENTROPY] Cui et al. The Entropy Mechanism of RL for Reasoning LMs. arXiv 2505.22617 (abstract only).

Curricula and start states
- [SC] Salimans, Chen. Learning Montezuma's Revenge from a Single Demonstration. arXiv 1812.03381.
- [GE] Ecoffet et al. First return, then explore. Nature 2021, arXiv 2004.12919.
- [BACKPLAY] Resnick et al. Backplay. arXiv 1807.06919.
- [JSRL] Uchendu et al. Jump-Start RL. arXiv 2204.02372.
- [PREFIX] PrefixRL. arXiv 2601.18795 (preprint). [POPE] Qu et al. arXiv 2601.18779 (preprint).
- [PLR] Jiang, Grefenstette, Rocktaschel. Prioritized Level Replay. arXiv 2010.03934.
- [ACCEL] Parker-Holder et al. 2022; robust PLR, arXiv 2203.01302.
- [SFL] Rutherford et al. No Regrets (Sampling For Learnability). NeurIPS 2024, arXiv 2408.15099.
- [SIL] Oh et al. Self-Imitation Learning. ICML 2018, arXiv 1806.05635.
- [PPOD] Libardi et al. Guided Exploration with PPO using a Single Demonstration. arXiv 2007.03328.
- [CRAFTAX-CUR] Anchor-and-Harvest Curriculum for Craftax. arXiv 2610.15328 (preprint, 3 seeds).
- [STABLE] Training Stability under Adaptive Curricula. arXiv 2611.08787 (abstract only).

Planning and sample efficiency
- [GUMBEL] Danihelka et al. Policy improvement by planning with Gumbel. ICLR 2022.
- [SMZ] Antonoglou et al. Stochastic MuZero. ICLR 2022 (abstract only).
- [LZ] Niu et al. LightZero. NeurIPS 2023, arXiv 2310.08348 (first 100k characters).
- [EZV2] Wang et al. EfficientZero V2. ICML 2024, arXiv 2403.00564.
- [SPARTA] Lerer et al. Improving Policies via Search in Cooperative Partially Observable Games. AAAI 2020 (abstract only).
- [TWM] Dedieu et al. Improving Transformer World Models for Data-Efficient RL. ICML 2025 (abstract only).

Human play (community sources; no statistics)
- [WIKI-BA] balatrowiki.org/w/Blinds_and_Antes. [WIKI-NAN] balatrowiki.org/w/Naneinf and /w/Endless_Mode.
- [WIKI-GUIDE] balatrowiki.org/w/Guide:_naneinf. [WIKI-ST] balatrowiki.org/w/Stickers, /w/Stakes, /w/Strategy, /w/Tags.
- [STEAM] Steam Community threads on endless scaling (app 2379780, discussions 596263145435076441 and 4308326918580011336).
- [STEAM-HS] Steam thread "how do you win at high stakes" (app 2379780, discussion 4293691486113242157).
- [GUIDE-MAN] The Mancunion, A guide to Gold Stake Balatro (2025). [GUIDE-SW] Switchblade Gaming Gold Stake guide.
  [GUIDE-HUB] Gold stake guide, so-balatro-hub. Games.gg economy guide.
