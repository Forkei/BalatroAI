//! Pure-Rust env core: observation building, masks, action validation,
//! reward. No PyO3 here — `lib.rs` wraps this for Python, `tests/` unit
//! tests it directly.

use crate::catalog::{self, catalog};
use crate::spec::*;
use balatro_engine::card::{Card, Edition as CardEdition, Enhancement, Seal, Suit};
use balatro_engine::consumables as cons;
use balatro_engine::content;
use balatro_engine::game::{BlindKind, BlindState, Game, State, PERISHABLE_ROUNDS};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::item_gen::{center_set, Edition as GenEdition, GenCard};
use balatro_engine::scoring::BossState;
use balatro_engine::tactics::{Choice, Scope, Tactician, TacticianKind, TacticsConfig};
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// How far a round's score beat its requirement: log10(chips / req) / decades, clamped to
/// [0, 1]. 0 when the requirement is not a positive finite number (the NaN blind of ante 39),
/// when the score is NaN or does not exceed the requirement; 1 for an infinite score against
/// a finite requirement. Always finite.
pub fn clear_margin(chips: f64, req: f64, decades: f64) -> f64 {
    if !(req.is_finite() && req > 0.0) || chips.is_nan() || !(decades > 0.0) {
        return 0.0;
    }
    if chips == f64::INFINITY {
        return 1.0;
    }
    if chips <= req {
        return 0.0;
    }
    ((chips / req).log10() / decades).clamp(0.0, 1.0)
}

#[derive(Clone, Debug)]
pub struct RewardConfig {
    /// Blind cleared -> blind_base * ante / goal (the goal ante, 8 by default).
    pub blind_base: f64,
    /// Extra on boss blinds -> boss_extra * ante / goal.
    pub boss_extra: f64,
    /// Bonus when the goal ante's boss falls (the first win at the default goal).
    pub win_bonus: f64,
    /// On game over: loss_frac_scale * ln(1+chips)/ln(1+blind_chips).
    pub loss_frac_scale: f64,
    /// Per-round score shaping: on blind clear, score_coef * ln(1 + chips
    /// scored this round). Default 0.0 (no effect — backward compatible).
    pub score_coef: f64,
    /// Gold-farming shaping: money_coef * (dollars gained this step).
    /// Summed over a round this rewards net money gained. Default 0.0
    /// (no effect — backward compatible).
    pub money_coef: f64,
    /// Deck-quality potential shaping: deck_quality_coef * (Φ(deck') − Φ(deck)),
    /// where Φ is [`deck_phi`] over the draw pile. Potential-based (telescoping)
    /// so it leaves the optimal policy unchanged; nudges the agent to thin /
    /// improve its deck. Default 0.0 (byte-identical reward — no effect).
    pub deck_quality_coef: f64,
    /// Per-step living cost: out.reward -= step_penalty each step. Discourages
    /// no-op stall loops (e.g. spamming move-joker to avoid risking a play) and
    /// rewards reaching goals efficiently. Default 0.0 (no effect).
    pub step_penalty: f64,
    /// Depth after the win: once the goal ante's boss has fallen (`endless` keeps the run going),
    /// every boss cleared at a NEW deepest ante above the goal pays this amount, once per ante.
    /// Hieroglyph / Petroglyph lower the ante; re-clearing an ante already paid pays nothing.
    /// Default 0.0 (byte-identical reward, no effect).
    pub post_goal_ante: f64,
    /// Strength tie-breaker: a cleared blind pays margin_coef * [`clear_margin`], the number of
    /// decades by which the round's score beat the requirement, capped at `margin_decades`
    /// and scaled to [0, 1]. A blind cleared exactly pays 0, so survival alone is never paid.
    /// Default 0.0 (byte-identical reward, no effect).
    pub margin_coef: f64,
    /// Decades of overkill at which the tie-breaker is paid in full (1.0 = ten times the
    /// requirement). Default 1.0.
    pub margin_decades: f64,
    /// Temporary hand-type push (docs: engine-py/README.md, `reward_type_play`): a bonus paid once per
    /// PLAY whose SCORED hand type (the engine's, after the boss rules: a play rejected by The Mouth /
    /// The Eye / The Psychic pays nothing) has a bonus here. Indexed like `HAND_TYPES` (code k of the
    /// build goals = index k - 1). `None` (the default, also `{}`) = byte-identical reward and obs.
    /// `Some` also switches on the per-type play counters (`finished_type_plays`), even with zeros.
    pub type_play: Option<[f64; 12]>,
}

impl Default for RewardConfig {
    fn default() -> Self {
        RewardConfig {
            blind_base: 0.15,
            boss_extra: 0.10,
            win_bonus: 2.0,
            loss_frac_scale: 0.1,
            score_coef: 0.0,
            money_coef: 0.0,
            deck_quality_coef: 0.0,
            step_penalty: 0.0,
            post_goal_ante: 0.0,
            margin_coef: 0.0,
            margin_decades: 1.0,
            type_play: None,
        }
    }
}

/// Deck-quality potential Φ(deck) for the optional deck-quality reward shaping.
/// Computed over the DRAW PILE (`game.deck.cards`, the obs `n_deck` pool):
/// rewards face cards, average rank and enhanced cards, and penalizes raw size
/// (thinning). Used only as a potential difference Φ(s')−Φ(s), so the choice of
/// weights cannot change the optimal policy — only shape the learning signal.
pub fn deck_phi(g: &Game) -> f64 {
    const W_FACE: f64 = 0.5;
    const W_RANK: f64 = 0.1;
    const W_SIZE: f64 = 0.05;
    const W_ENH: f64 = 0.3;
    let cards = &g.deck.cards;
    let n = cards.len();
    if n == 0 {
        return 0.0;
    }
    let face = cards.iter().filter(|c| (11..=13).contains(&c.id)).count() as f64;
    let mean_nominal = cards.iter().map(|c| c.nominal()).sum::<f64>() / n as f64;
    let enh = cards
        .iter()
        .filter(|c| c.enhancement != Enhancement::None)
        .count() as f64;
    W_FACE * face + W_RANK * mean_nominal - W_SIZE * n as f64 + W_ENH * enh
}

/// Which unlock profile a fresh run starts from (domain randomization).
/// `Fresh` = content.rs base pool (105 unlocked jokers, current default);
/// `Full` = every unlockable also available (all 150 jokers); `Random` =
/// sample a new unlock set every reset, derived deterministically from the
/// episode seed (see [`select_unlocks`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum UnlockMode {
    #[default]
    Fresh,
    Full,
    Random,
}

#[derive(Clone, Debug)]
pub struct EnvConfig {
    /// Continue past the ante-8 win (terminated stays false on win).
    pub endless: bool,
    /// Step cap -> truncated.
    pub max_steps: u32,
    pub reward: RewardConfig,
    /// Unlock-set domain randomization (train across fresh <-> full).
    pub unlock_mode: UnlockMode,
    /// `Random` mode branch probabilities: with `unlock_p_fresh` sample the
    /// empty (fresh) set, with `unlock_p_full` the full set, otherwise a
    /// "middle" subset of size Uniform{0..=45}. Must be >= 0 and sum <= 1.
    pub unlock_p_fresh: f64,
    pub unlock_p_full: f64,
    /// Force every boss blind to this key (e.g. "bl_eye"). Testing / targeted
    /// training on a specific boss; `None` = normal boss draw.
    pub force_boss: Option<String>,
    /// Difficulty stake (1 = White … 8 = Gold). Applies the full modifier
    /// ladder (game.lua:2049-2059) at reset.
    pub stake: u8,
    /// Selected deck (Back): index into `content::BACKS` (0 = b_red …
    /// 14 = b_erratic). Applies the Back's `apply_to_run` at reset.
    pub deck: u8,
    /// Env revision, selected with the `obs_version` config key: 3 (legacy,
    /// bit-identical to the pre-v4 env; the v4 fields exist but stay zero), 4
    /// (docs/V4_DESIGN.md section 3, see [`crate::obs_v4`]) or 5 (revision 4
    /// plus the content and information the audit of 2026-11-21 found missing:
    /// the development log section 21, see [`crate::obs_r5`]). Revisions 3 and
    /// 4 are bit-identical to the env before revision 5 existed.
    pub obs_version: u8,
    /// Mask `skip_blind` when the offered skip tag's effect is not modeled by
    /// the engine (none today: all 24 tags are modeled, so the mask is inert). Default: off in v3, on in v4.
    pub mask_unmodeled_skips: bool,
    /// MOVE BUDGET: maximum number of CONSECUTIVE `move_joker` actions per env
    /// before `move_joker` is masked until another action is taken. 0 = always
    /// illegal; negative = unlimited. Default: -1 in v3, 3 in v4.
    pub move_budget: i32,
    /// v4 only: compute the exact score preview (`sub_play` and the preview
    /// columns of `g_pv`). `false` is the no-preview control arm (the pace /
    /// blind columns of `g_pv` stay). Default true.
    pub preview: bool,
    /// The ENGINE orders the jokers (the development log section 6,
    /// `balatro_engine::joker_order`): the hand-independent macro order after
    /// every joker-set change and after each blind selection (Amber Acorn
    /// shuffles there), plus a per-hand re-order while a Blueprint / Brainstorm
    /// is owned. Reordering is a free, legal player action in the real game, so
    /// this is the agent delegating it, not a rule change. `move_joker` is then
    /// masked, except (budget 2) while a Ceremonial Dagger is owned: which
    /// neighbour it eats is a real decision the macro never makes. Default off.
    pub auto_order: bool,
    /// Per-episode stake sampling for training across difficulties: relative
    /// weights of stakes 1..=8 (need not sum to 1). `None` = every episode at
    /// `stake`. The draw is a pure function of the episode seed
    /// ([`mix_choice`]), so a replayed seed is the same game.
    pub stake_mix: Option<[f64; 8]>,
    /// Per-episode deck sampling: relative weights over `content::BACKS`
    /// (15 decks, index 0 = Red). `None` = every episode on `deck`.
    pub deck_mix: Option<[f64; 15]>,
    /// GOAL HORIZON (the development log "Goal horizons"): the ante whose boss
    /// ends the episode with the win bonus, and the ante the progress reward and
    /// the two horizon observation columns are scaled by. An env-level objective
    /// only: the engine's `Game::win_ante` (8: showdown bosses, `Game::won`, item
    /// generation) is never touched. `None` (default) = the game's own
    /// `win_ante`, i.e. 8 (or a start rung's horizon), bit-identical to the env
    /// before goals existed.
    pub goal_ante: Option<i32>,
    /// Per-episode goal sampling: `(ante, relative weight)` pairs, sorted by
    /// ante, every ante >= 1 once. Drawn from the episode seed like `stake_mix`
    /// ([`mix_choice`] with [`MIX_SALT_GOAL`]). `None` = `goal_ante`.
    pub goal_mix: Option<Vec<(i32, f64)>>,
    /// Start kit (`crate::kit`): episodes that begin holding jokers /
    /// consumables / vouchers / money, either one explicit kit or one drawn per
    /// episode from a hash of the seed. `None` (default) = every episode is a
    /// plain start, bit-identical to a build without the key.
    pub start_kit: Option<crate::kit::KitConfig>,
    /// In-round tactician (`balatro_engine::tactics`, docs/TACTICS.md): when set,
    /// the env REPLACES the policy's play / discard action by the solver's
    /// choice before applying it (see `tactician_scope`). `None` (default) = off.
    pub tactician: Option<TacticianKind>,
    /// Determinized worlds per decision (Lookahead1 / Rollout).
    pub tactician_k: usize,
    /// `Plays`: override only the SUBSET when the policy chose to play;
    /// `Hand`: override the play-or-discard decision and the subset whenever
    /// the policy submits a play or a discard.
    pub tactician_scope: Scope,
    /// Shadow mode: compute the solver's decision (scope Hand) for every
    /// play / discard the policy submits and record agreement statistics
    /// (`EnvCore::tac_stats`), but apply the policy's own action.
    pub tactician_shadow: bool,
    /// The tactician only acts (and, in shadow mode, only records) while the
    /// game's ante is <= this; 0 = every ante.
    pub tactician_max_ante: i32,
    /// v4 preview, hidden cards: `true` (default) withholds a play's preview
    /// because of a face-down card that stays in hand only when that card could
    /// change the score (`PlayPreview::held_hidden_matters`); `false` is the
    /// strict pre-window rule (any held face-down card blanks every row), kept
    /// so old observations can be reproduced bit for bit
    /// (`precise_facedown` config key).
    pub precise_facedown: bool,
    /// CARD ORDER (`balatro_engine::card_order`, the development log "Card order"):
    /// the player may drag hand cards, which sets the order played cards score in
    /// and the order held cards apply their effects. `true`: the ENGINE seats the
    /// best arrangement (exact luck-free preview, played AND held order) just
    /// before every play, and the `sub_play` rows show each subset under its own
    /// best arrangement, so what is shown is what will happen. Default: on at
    /// `obs_version` 5 ([`EnvConfig::with_obs_version`], `lib.rs::parse_config`),
    /// off below = today's fixed rank-descending order, bit for bit.
    pub auto_card_order: bool,
    /// CLICK ORDER FOR TWO-CARD CONSUMABLES: `true` = the env honours the order of
    /// the target list the policy emits for The Death: the LAST target is the card
    /// that is copied onto the other (the env drags it to the right first, like a
    /// human; the real game copies the rightmost selected card, card.lua:1112-1117).
    /// Default: on at `obs_version` 5, off below = the engine's old rule (the card
    /// at the higher hand slot is always the source).
    pub ordered_targets: bool,
    /// WALL STARTS (`crate::wallstart`, docs/WALL_STARTS.md): a training-only key of the VECTOR env.
    /// Lanes of the listed stakes that reach the first blind-select of an ante in the range feed a
    /// shared snapshot ring; a share of auto-resets restores a snapshot (re-sampled into a fair
    /// world) instead of starting a new game. Read by `VecCore::new` only; the single env refuses
    /// it. `None` (default) = every reset is a new game, bit-identical to a build without the key.
    pub wall_starts: Option<crate::wallstart::WallCfg>,
    /// BUILD GOALS (`crate::build`, docs/BUILD_GOALS.md): a per-episode hand-type objective told
    /// to the net (`g_build`) and enforced by the play mask (`Masks::build`). `None` (default) =
    /// no goal, bit-identical observations and masks to a build without the keys.
    pub build: Option<crate::build::BuildCfg>,
    /// CHALLENGE EPISODES (the development log 29.26, package 4): one of the game's 20 challenges
    /// (index into `balatro_engine::challenge::CHALLENGES`) for EVERY episode. A challenge episode
    /// is what `G.FUNCS.start_challenge_run` starts: stake 1, the Challenge Deck, the challenge's own
    /// kit, restrictions and rules. It ignores `stake`, `stake_mix`, `deck`, `deck_mix` and
    /// `start_kit`, and is excluded from rungs and wall starts. `None` (default) = no challenge,
    /// bit-identical to a build without the key.
    pub challenge: Option<u8>,
    /// Per-episode challenge sampling: relative weights over the 20 challenges (indices 0..20) and,
    /// at index 20, plain games (the episode then follows `stake` / `stake_mix` / `deck` ...). Drawn
    /// from the episode seed ([`mix_choice`] with [`MIX_SALT_CHALLENGE`]), so a replayed seed is the
    /// same challenge. Excludes `challenge`.
    pub challenge_mix: Option<[f64; N_CHALLENGES + 1]>,
}

/// Number of challenges (`G.CHALLENGES`).
pub const N_CHALLENGES: usize = 20;

impl EnvConfig {
    /// The challenge (index into `CHALLENGES`) the episode with this seed plays: `challenge`, or the
    /// `challenge_mix` draw; `None` = a plain episode. A pure function of `(seed, config)`.
    pub fn challenge_for(&self, seed: &str) -> Option<u8> {
        match &self.challenge_mix {
            Some(w) => {
                let i = mix_choice(seed, MIX_SALT_CHALLENGE, w);
                (i < N_CHALLENGES).then_some(i as u8)
            }
            None => self.challenge,
        }
    }
}

/// Salts of the per-episode draws made from the seed string (the unlock set
/// uses the unsalted stream).
pub const MIX_SALT_STAKE: u64 = 0x5354_414B_4500_0001;
pub const MIX_SALT_DECK: u64 = 0x4445_434B_0000_0002;
pub const MIX_SALT_GOAL: u64 = 0x474F_414C_0000_0003;
pub const MIX_SALT_CHALLENGE: u64 = 0x4348_414C_0000_0004;

/// The goal ante an episode with this seed gets under a `goal_mix` (same draw
/// as the env's reset).
pub fn mix_goal(seed: &str, mix: &[(i32, f64)]) -> i32 {
    let w: Vec<f64> = mix.iter().map(|m| m.1).collect();
    mix[mix_choice(seed, MIX_SALT_GOAL, &w)].0
}

/// Index drawn from `weights` (non-negative, not all zero) as a pure function
/// of `(seed, salt)`: FNV-1a(seed) ^ salt through one splitmix64 step.
pub fn mix_choice(seed: &str, salt: u64, weights: &[f64]) -> usize {
    let total: f64 = weights.iter().filter(|w| **w > 0.0).sum();
    debug_assert!(total > 0.0);
    let mut x = (fnv1a(seed) ^ salt).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let mut u = (x >> 11) as f64 / (1u64 << 53) as f64 * total;
    let mut last = 0;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            if u < w {
                return i;
            }
            u -= w;
            last = i;
        }
    }
    last
}

/// `auto_card_order`: drag the cards of the play (and the held cards) into the best
/// arrangement before the engine plays them (a free, legal player action).
fn seat_best_card_order(g: &mut Game, pos: &[usize]) {
    if let Some(b) = g.best_card_order(pos) {
        if b.changed {
            g.apply_card_order(pos, &b.order);
        }
    }
}

/// `ordered_targets`: the last of two Death targets is the card that gets copied.
fn seat_death_targets(g: &mut Game, targets: &[usize]) {
    if let [dest, source] = *targets {
        g.arrange_death_targets(dest, source);
    }
}

/// The limit the env passes to the joker-order search (`best_joker_order_*_with`):
/// exhaustive up to 5 jokers (5! = 120 distinct orders), hill-climb above (the study's
/// recommended setting: exact on every checked board, 3-20x cheaper at 6-7 jokers). The
/// engine's own default for callers that pass no limit is `joker_order::EXHAUSTIVE_LIMIT`
/// = 720 (6 jokers); the two are different knobs, both current. At revision 5 the row can
/// hold 24 jokers: the hill-climb handles them (`capacity_env.rs::auto_order_handles_the_full_joker_row`).
const AUTO_ORDER_EXHAUSTIVE: usize = 120;

impl EnvConfig {
    /// Config with `obs_version` set and the per-version defaults of the
    /// behaviour keys applied (v4: skip mask on, move budget 3, preview on).
    pub fn with_obs_version(mut self, v: u8) -> EnvConfig {
        self.obs_version = v;
        self.mask_unmodeled_skips = v >= OBS_VERSION_4;
        self.move_budget = if v >= OBS_VERSION_4 { 3 } else { -1 };
        self.preview = true;
        // Revision 5 means all three handicap packages together (the development log
        // sections 21 to 24): besides the content / information and the reach / capacity
        // of the revision itself, the ENGINE seats the best card arrangement before every
        // play (`auto_card_order`) and honours the click order of two-card Death targets
        // (`ordered_targets`). Below revision 5 both stay off, bit for bit.
        self.auto_card_order = v >= OBS_VERSION_5;
        self.ordered_targets = v >= OBS_VERSION_5;
        self
    }

    #[inline]
    pub fn is_v4(&self) -> bool {
        self.obs_version >= OBS_VERSION_4
    }

    /// Env revision 5 (and later): see the `obs_version` field.
    #[inline]
    pub fn is_v5(&self) -> bool {
        self.obs_version >= OBS_VERSION_5
    }
}

impl Default for EnvConfig {
    fn default() -> Self {
        EnvConfig {
            endless: false,
            max_steps: 10_000,
            reward: RewardConfig::default(),
            unlock_mode: UnlockMode::Fresh,
            unlock_p_fresh: 0.25,
            unlock_p_full: 0.25,
            force_boss: None,
            stake: 1,
            deck: 0,
            obs_version: OBS_VERSION_3,
            mask_unmodeled_skips: false,
            move_budget: -1,
            preview: true,
            auto_order: false,
            stake_mix: None,
            deck_mix: None,
            goal_ante: None,
            goal_mix: None,
            start_kit: None,
            tactician: None,
            tactician_k: 16,
            tactician_scope: Scope::Plays,
            tactician_shadow: false,
            tactician_max_ante: 0,
            precise_facedown: true,
            auto_card_order: false,
            ordered_targets: false,
            wall_starts: None,
            build: None,
            challenge: None,
            challenge_mix: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tactician statistics (shadow / override bookkeeping)
// ---------------------------------------------------------------------------

/// `EnvCore::tac_stats` layout: `[hands_left 0..=5][discards_left 0..=5][TS_FIELDS]`
/// (hands / discards clamped to 5, values BEFORE the action), summed over every
/// play / discard the policy submitted while a tactician was configured.
pub const TS_HANDS: usize = 6;
pub const TS_DISCARDS: usize = 6;
pub const TS_FIELDS: usize = 16;
pub const TS_LEN: usize = TS_HANDS * TS_DISCARDS * TS_FIELDS;
/// Field indices.
pub const TSF_N: usize = 0; // decisions seen
pub const TSF_POL_PLAY: usize = 1; // the policy chose a play
pub const TSF_TAC_PLAY: usize = 2; // the solver chose a play
pub const TSF_TYPE_AGREE: usize = 3; // both play or both discard
pub const TSF_SUBSET_AGREE: usize = 4; // identical action (type and cards)
pub const TSF_IN_CANDS: usize = 5; // the policy's action is in the solver's candidate set (shadow only)
pub const TSF_NONE: usize = 6; // the solver returned no decision
pub const TSF_SHORTCUT: usize = 7; // decided without search (best play clears)
pub const TSF_SIMS: usize = 8; // candidate x world simulations
pub const TSF_NS: usize = 9; // solver wall time, ns
pub const TSF_CANDS: usize = 10; // sum of candidate counts
pub const TSF_OVERRIDDEN: usize = 11; // the applied action differs from the policy's
// The next four are computed in shadow mode only, from the exact luck-free preview of the
// REAL hand (statistics, never used for a decision):
pub const TSF_SAME_SCORING: usize = 12; // both play, and the same cards score
pub const TSF_NET_BEST: usize = 13; // the policy plays and its play scores the best previewed score
pub const TSF_NET_LESS: usize = 14; // the policy plays and a better previewed score existed
pub const TSF_SOL_LESS: usize = 15; // the solver plays and a better previewed score existed

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    SelectBlind,
    SkipBlind,
    /// Hand positions (0-based) to play, 1..=5 cards.
    Play(Vec<usize>),
    Discard(Vec<usize>),
    SellJoker(usize),
    SellConsumable(usize),
    /// (inventory slot, hand-position targets; the engine ignores their order,
    /// The Death copies onto the left card of the pair).
    UseConsumable(usize, Vec<usize>),
    /// (from slot, to slot).
    MoveJoker(usize, usize),
    /// Shop row: 0..6 card slots, 6 = voucher.
    Buy(usize),
    /// Shop card slot holding a consumable (untargeted use only).
    BuyAndUse(usize),
    Reroll,
    /// Booster row 0..2.
    OpenPack(usize),
    /// (pack card index, hand-position targets for targeted tarots).
    PickPackCard(usize, Vec<usize>),
    SkipPack,
    CashOut,
    EndShop,
    /// Pay $10 and redraw the ante's boss (blind-select screen; revision 5).
    RerollBoss,
    /// Revision 5: swap the hand card in window-space slot `.0` (outside the
    /// 10-slot play window) with the one in window slot `.1`. Both are WINDOW
    /// slots, never translated by [`EnvCore::action_from_window`]; the game state
    /// does not change, only how the hand is shown (see [`HandPerm`]).
    Reach(usize, usize),
}

impl Action {
    pub fn type_index(&self) -> usize {
        match self {
            Action::SelectBlind => A_SELECT_BLIND,
            Action::SkipBlind => A_SKIP_BLIND,
            Action::Play(_) => A_PLAY,
            Action::Discard(_) => A_DISCARD,
            Action::SellJoker(_) => A_SELL_JOKER,
            Action::SellConsumable(_) => A_SELL_CONSUMABLE,
            Action::UseConsumable(..) => A_USE_CONSUMABLE,
            Action::MoveJoker(..) => A_MOVE_JOKER,
            Action::Buy(_) => A_BUY,
            Action::BuyAndUse(_) => A_BUY_AND_USE,
            Action::Reroll => A_REROLL,
            Action::OpenPack(_) => A_OPEN_PACK,
            Action::PickPackCard(..) => A_PICK_PACK_CARD,
            Action::SkipPack => A_SKIP_PACK,
            Action::CashOut => A_CASH_OUT,
            Action::EndShop => A_END_SHOP,
            Action::RerollBoss => A_REROLL_BOSS,
            Action::Reach(..) => A_REACH,
        }
    }
}

// ---------------------------------------------------------------------------
// The policy window over the hand
// ---------------------------------------------------------------------------

/// How the observation / action space shows the hand.
///
/// The play / discard head addresses hand slots `0..HAND_WINDOW`; cards at
/// slot >= `HAND_WINDOW` are visible hand tokens but cannot be selected (the
/// hand is sorted high rank first, so they are the lowest cards; documented
/// limit, see engine-py/README.md). Two things move cards into the window:
///
/// * the Cerulean Bell forces a random hand card into every play and discard
///   (blind.lua:572-587, `forced_selection`), and a forced card the policy
///   cannot address would make every play illegal. When the forced card sits at
///   real hand index `f >= HAND_WINDOW`, the observation swaps it with the last
///   window slot `HAND_WINDOW - 1` (derived from the game state, every revision);
/// * revision 5 only: the reach action (`Action::Reach`), a swap of an outside
///   slot with a window slot chosen by the policy, the equivalent of a human
///   dragging a card next to the others. The swaps are stored by `EnvCore`
///   (`reach`), applied after the Cerulean swap, and undone by any other action.
///
/// Hand token `k`, `card_mask[k]`, `card_forced_mask[k]`, preview subset rows,
/// `a_sub` and hand-target indices ALL speak window slots; [`HandPerm::map`]
/// converts a window slot to the real hand index and [`HandPerm::unmap`] the
/// other way. Identity for every hand of at most `HAND_WINDOW` cards without a
/// reach, and whenever the forced card is already inside the window (so for all
/// hands of <= 8 cards the observation is the one it always was).
///
/// Engine actions (`Action::Play(pos)`, targets, `legal_actions()`, the
/// tactician, `Game::play`) always use REAL hand positions; only the policy
/// interface (arrays, `a_sub`, `"slots": "window"` dict actions) is permuted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandPerm {
    /// Hand length the table covers; 0 = identity (no table).
    n: u8,
    /// `p[slot] = real hand index` for `slot < n`.
    p: [u8; MAX_HAND_R5],
}

impl Default for HandPerm {
    fn default() -> Self {
        HandPerm::IDENTITY
    }
}

impl HandPerm {
    pub const IDENTITY: HandPerm = HandPerm { n: 0, p: [0; MAX_HAND_R5] };

    /// The permutation of a game state alone (the Cerulean swap, see the type
    /// docs). `cap` is the number of hand tokens the revision shows.
    pub fn of_game(g: &Game, cap: usize) -> HandPerm {
        let n = g.hand.len();
        if n <= HAND_WINDOW {
            return HandPerm::IDENTITY;
        }
        // Forced cards past the token / mask range are invisible to the masks
        // already; leave them alone.
        match (HAND_WINDOW..n.min(cap)).find(|&i| g.hand[i].forced_selection) {
            Some(f) => {
                let mut h = HandPerm::identity_of(n.min(cap));
                h.swap_slots(HAND_WINDOW - 1, f);
                h
            }
            None => HandPerm::IDENTITY,
        }
    }

    /// The identity over `n` hand cards with a table, ready for swaps.
    fn identity_of(n: usize) -> HandPerm {
        let mut p = [0u8; MAX_HAND_R5];
        for (i, x) in p.iter_mut().enumerate().take(n) {
            *x = i as u8;
        }
        HandPerm { n: n as u8, p }
    }

    /// Exchange what window slots `a` and `b` show (both `< n`).
    pub fn swap_slots(&mut self, a: usize, b: usize) {
        debug_assert!(a < self.n as usize && b < self.n as usize);
        self.p.swap(a, b);
    }

    /// `of_game` followed by the reach swaps (window-space pairs, in order).
    pub fn of_game_with_reach(g: &Game, cap: usize, reach: &[(u8, u8)]) -> HandPerm {
        let base = HandPerm::of_game(g, cap);
        if reach.is_empty() {
            return base;
        }
        let n = g.hand.len().min(cap);
        let mut h = if base.is_identity() { HandPerm::identity_of(n) } else { base };
        for &(a, b) in reach {
            if (a as usize) < n && (b as usize) < n {
                h.swap_slots(a as usize, b as usize);
            }
        }
        h
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.n == 0
    }

    /// Window slot -> real hand index.
    #[inline]
    pub fn map(&self, k: usize) -> usize {
        if k < self.n as usize {
            self.p[k] as usize
        } else {
            k
        }
    }

    /// Real hand index -> window slot (the inverse of [`HandPerm::map`]).
    #[inline]
    pub fn unmap(&self, r: usize) -> usize {
        if r < self.n as usize {
            (0..self.n as usize).find(|&k| self.p[k] as usize == r).unwrap_or(r)
        } else {
            r
        }
    }

    /// Real hand positions of a set of window slots, ascending (the order the
    /// game plays highlighted cards in).
    pub fn real_sorted(&self, slots: &[usize]) -> Vec<usize> {
        let mut v: Vec<usize> = slots.iter().map(|&k| self.map(k)).collect();
        v.sort_unstable();
        v
    }

    /// Window slots of a set of real hand positions, ascending.
    pub fn window_sorted(&self, real: &[usize]) -> Vec<usize> {
        let mut v: Vec<usize> = real.iter().map(|&r| self.unmap(r)).collect();
        v.sort_unstable();
        v
    }
}

// ---------------------------------------------------------------------------
// Observation / masks containers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Obs {
    pub hand: Vec<f32>,           // MAX_HAND * F_CARD
    pub jokers_id: Vec<i64>,      // MAX_JOKERS
    pub jokers: Vec<f32>,         // MAX_JOKERS * F_JOKER
    pub consumables_id: Vec<i64>, // MAX_CONS
    pub consumables: Vec<f32>,    // MAX_CONS * F_CONS
    pub shop_id: Vec<i64>,        // N_SHOP
    pub shop: Vec<f32>,           // N_SHOP * F_SHOP
    pub pack_id: Vec<i64>,        // MAX_PACK
    pub pack: Vec<f32>,           // MAX_PACK * F_CARD
    pub pack_effect: Vec<f32>,    // MAX_PACK * F_CE (consumable-effect block; obs-v3)
    pub deck_remaining: Vec<f32>, // DECK_REMAINING
    pub deck_aux: Vec<f32>,       // DECK_AUX
    pub deck_mods: Vec<f32>,      // MAX_DECK_MODS * F_CARD (H1 joint tokens)
    pub global: Vec<f32>,         // GLOBAL_LEN
    pub global_ids: Vec<i64>,     // GLOBAL_IDS_LEN
    // ---- obs v4 (all zero unless `EnvConfig::obs_version == 4`) ----
    pub sub_play: Vec<f32>, // N_SUB * F_SUB_PLAY
    pub g_pv: Vec<f32>,     // G_PV_LEN
    pub shop_x: Vec<f32>,   // N_SHOP * F_SHOP_X
    pub pack_x: Vec<f32>,   // MAX_PACK * F_SHOP_X
    pub jokers_x: Vec<f32>, // MAX_JOKERS * F_JOKER_X
    pub g_x: Vec<f32>,      // G_X_LEN
    // ---- obs revision 5 (all zero unless `EnvConfig::obs_version >= 5`) ----
    pub g_r5: Vec<f32>,   // G_R5_LEN
    pub tok_r5: Vec<f32>, // R5T_ROWS * F_CARD
    /// Rows past the v3 / v4 capacities (hand tokens 16.., jokers 10.., consumables 4..,
    /// Voucher-Tag vouchers 2..; layout `X5_*` in spec.rs). Zero below revision 5.
    pub x5: Vec<f32>,    // X5_LEN
    pub x5_id: Vec<i64>, // X5_ID_LEN
    /// Build goals: one-hot of the current goal (`HAND_TYPES` order), zero without one.
    pub g_build: Vec<f32>, // G_BUILD_LEN
}

/// Mutable, zero-initialised view of one observation (same fields and lengths
/// as [`Obs`]); backed either by an `Obs`'s Vecs or by one packed batch row.
pub struct ObsMut<'a> {
    pub hand: &'a mut [f32],
    pub jokers_id: &'a mut [i64],
    pub jokers: &'a mut [f32],
    pub consumables_id: &'a mut [i64],
    pub consumables: &'a mut [f32],
    pub shop_id: &'a mut [i64],
    pub shop: &'a mut [f32],
    pub pack_id: &'a mut [i64],
    pub pack: &'a mut [f32],
    pub pack_effect: &'a mut [f32],
    pub deck_remaining: &'a mut [f32],
    pub deck_aux: &'a mut [f32],
    pub deck_mods: &'a mut [f32],
    pub global: &'a mut [f32],
    pub global_ids: &'a mut [i64],
    pub sub_play: &'a mut [f32],
    pub g_pv: &'a mut [f32],
    pub shop_x: &'a mut [f32],
    pub pack_x: &'a mut [f32],
    pub jokers_x: &'a mut [f32],
    pub g_x: &'a mut [f32],
    pub g_r5: &'a mut [f32],
    pub tok_r5: &'a mut [f32],
    pub x5: &'a mut [f32],
    pub x5_id: &'a mut [i64],
    pub g_build: &'a mut [f32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Masks {
    pub action_type: [bool; N_ACTION_TYPES],
    pub card: [bool; MAX_HAND],
    pub card_forced: [bool; MAX_HAND],
    pub joker_sell: [bool; MAX_JOKERS],
    pub joker_move: [bool; MAX_JOKERS],
    pub consumable_sell: [bool; MAX_CONS],
    pub consumable_use: [bool; MAX_CONS],
    pub shop_buy: [bool; N_SHOP],
    pub shop_buy_and_use: [bool; N_SHOP],
    pub pack_open: [bool; N_PACKS],
    pub pack_pick: [bool; MAX_PACK],
    /// [[play_min, play_max], [discard_min, discard_max]] (0,0 = n/a).
    pub select_bounds: [[i32; 2]; 2],
    /// Per consumable slot: (min,max) hand targets; (0,0) = untargeted;
    /// (-1,-1) = not usable. Bounds are necessary, not sufficient (Aura
    /// additionally needs an edition-free target — step() validates).
    pub use_target_bounds: [[i32; 2]; MAX_CONS],
    // ---- revision 5: the entries past the v3 / v4 capacities (all false / (-1,-1)
    // below revision 5), same meaning as the base arrays, see `spec.rs` `MX5_*` ----
    pub card_x: [bool; HAND_X5],
    pub card_forced_x: [bool; HAND_X5],
    pub joker_sell_x: [bool; JOK_X5],
    pub joker_move_x: [bool; JOK_X5],
    pub consumable_sell_x: [bool; CONS_X5],
    pub consumable_use_x: [bool; CONS_X5],
    /// Buy the Voucher-Tag voucher shown in `x5` shop row r (Buy index `N_SHOP + r`).
    pub shop_buy_x: [bool; VOUCH_X5],
    pub use_target_bounds_x: [[i32; 2]; CONS_X5],
    /// Build goals (`crate::build`): which window subsets a play may be (free without a goal).
    /// Window-subset space, so `obs_space` keeps it as it is. Packed as `play_sub_mask`.
    pub build: crate::build::BuildMask,
}

impl Masks {
    /// `card[i]` for any hand index `< MAX_HAND_R5` (the base array, then `card_x`).
    #[inline]
    pub fn card_at(&self, i: usize) -> bool {
        if i < MAX_HAND {
            self.card[i]
        } else {
            self.card_x.get(i - MAX_HAND).copied().unwrap_or(false)
        }
    }
    #[inline]
    pub fn card_forced_at(&self, i: usize) -> bool {
        if i < MAX_HAND {
            self.card_forced[i]
        } else {
            self.card_forced_x.get(i - MAX_HAND).copied().unwrap_or(false)
        }
    }
    #[inline]
    pub fn set_card(&mut self, i: usize, ok: bool, forced: bool) {
        if i < MAX_HAND {
            self.card[i] = ok;
            self.card_forced[i] = forced;
        } else {
            self.card_x[i - MAX_HAND] = ok;
            self.card_forced_x[i - MAX_HAND] = forced;
        }
    }
    #[inline]
    pub fn joker_sell_at(&self, i: usize) -> bool {
        if i < MAX_JOKERS {
            self.joker_sell[i]
        } else {
            self.joker_sell_x.get(i - MAX_JOKERS).copied().unwrap_or(false)
        }
    }
    #[inline]
    pub fn consumable_sell_at(&self, i: usize) -> bool {
        if i < MAX_CONS {
            self.consumable_sell[i]
        } else {
            self.consumable_sell_x.get(i - MAX_CONS).copied().unwrap_or(false)
        }
    }
    #[inline]
    pub fn consumable_use_at(&self, i: usize) -> bool {
        if i < MAX_CONS {
            self.consumable_use[i]
        } else {
            self.consumable_use_x.get(i - MAX_CONS).copied().unwrap_or(false)
        }
    }
    #[inline]
    pub fn use_bounds_at(&self, i: usize) -> [i32; 2] {
        if i < MAX_CONS {
            self.use_target_bounds[i]
        } else {
            self.use_target_bounds_x.get(i - MAX_CONS).copied().unwrap_or([-1, -1])
        }
    }
    /// `shop_buy[i]` for any shop row (the base rows, then the `x5` voucher rows).
    #[inline]
    pub fn shop_buy_at(&self, i: usize) -> bool {
        if i < N_SHOP {
            self.shop_buy[i]
        } else {
            self.shop_buy_x.get(i - N_SHOP).copied().unwrap_or(false)
        }
    }
    /// Any joker sell / consumable use / voucher buy legal, over base and x5 entries.
    pub fn any_joker_sell(&self) -> bool {
        self.joker_sell.iter().chain(&self.joker_sell_x).any(|&b| b)
    }
    pub fn any_consumable_use(&self) -> bool {
        self.consumable_use.iter().chain(&self.consumable_use_x).any(|&b| b)
    }
    pub fn any_shop_buy(&self) -> bool {
        self.shop_buy.iter().chain(&self.shop_buy_x).any(|&b| b)
    }

    /// The masks as the policy sees them: `card` / `card_forced` re-indexed by
    /// window slot (see [`HandPerm`]). Everything else is unchanged.
    pub fn obs_space(&self, perm: HandPerm) -> Masks {
        if perm.is_identity() {
            return self.clone();
        }
        let mut m = self.clone();
        for k in 0..MAX_HAND_R5 {
            let r = perm.map(k);
            m.set_card(k, self.card_at(r), self.card_forced_at(r));
        }
        m
    }

    /// Write the masks into one packed row (`b`: `MASK_B` u8, `i`: `MASK_I`
    /// i32; layout in [`crate::packed`]).
    pub fn write_into(&self, b: &mut [u8], i: &mut [i32]) {
        use crate::packed::{MASK_B, MASK_B_FIELDS as BF, MASK_I};
        assert_eq!(b.len(), MASK_B, "masks write_into: u8 row length");
        assert_eq!(i.len(), MASK_I, "masks write_into: i32 row length");
        fn put(dst: &mut [u8], off: usize, src: &[bool]) {
            for (d, &s) in dst[off..off + src.len()].iter_mut().zip(src) {
                *d = s as u8;
            }
        }
        put(b, BF[0].offset, &self.action_type);
        put(b, BF[1].offset, &self.card);
        put(b, BF[2].offset, &self.card_forced);
        put(b, BF[3].offset, &self.joker_sell);
        put(b, BF[4].offset, &self.joker_move);
        put(b, BF[5].offset, &self.consumable_sell);
        put(b, BF[6].offset, &self.consumable_use);
        put(b, BF[7].offset, &self.shop_buy);
        put(b, BF[8].offset, &self.shop_buy_and_use);
        put(b, BF[9].offset, &self.pack_open);
        put(b, BF[10].offset, &self.pack_pick);
        let x = BF[11].offset;
        put(b, x + MX5_CARD, &self.card_x);
        put(b, x + MX5_FORCED, &self.card_forced_x);
        put(b, x + MX5_JOKER_SELL, &self.joker_sell_x);
        put(b, x + MX5_JOKER_MOVE, &self.joker_move_x);
        put(b, x + MX5_CONS_SELL, &self.consumable_sell_x);
        put(b, x + MX5_CONS_USE, &self.consumable_use_x);
        put(b, x + MX5_SHOP_BUY, &self.shop_buy_x);
        let pb = BF[12].offset;
        self.build.write_into(&mut b[pb..pb + BF[12].len]);
        i[0] = self.select_bounds[0][0];
        i[1] = self.select_bounds[0][1];
        i[2] = self.select_bounds[1][0];
        i[3] = self.select_bounds[1][1];
        for (k, bd) in self.use_target_bounds.iter().enumerate() {
            i[4 + 2 * k] = bd[0];
            i[5 + 2 * k] = bd[1];
        }
        let o = 4 + 2 * MAX_CONS;
        for (k, bd) in self.use_target_bounds_x.iter().enumerate() {
            i[o + 2 * k] = bd[0];
            i[o + 1 + 2 * k] = bd[1];
        }
    }

    /// The revision-5 mask entries as one `MASK_X5_LEN` vector (the dict API's
    /// `mask_x5`; same layout as the packed field).
    pub fn x5_vec(&self) -> Vec<bool> {
        let mut v = vec![false; MASK_X5_LEN];
        let mut put = |off: usize, src: &[bool]| v[off..off + src.len()].copy_from_slice(src);
        put(MX5_CARD, &self.card_x);
        put(MX5_FORCED, &self.card_forced_x);
        put(MX5_JOKER_SELL, &self.joker_sell_x);
        put(MX5_JOKER_MOVE, &self.joker_move_x);
        put(MX5_CONS_SELL, &self.consumable_sell_x);
        put(MX5_CONS_USE, &self.consumable_use_x);
        put(MX5_SHOP_BUY, &self.shop_buy_x);
        v
    }
}

impl Default for Masks {
    fn default() -> Self {
        Masks {
            action_type: [false; N_ACTION_TYPES],
            card: [false; MAX_HAND],
            card_forced: [false; MAX_HAND],
            joker_sell: [false; MAX_JOKERS],
            joker_move: [false; MAX_JOKERS],
            consumable_sell: [false; MAX_CONS],
            consumable_use: [false; MAX_CONS],
            shop_buy: [false; N_SHOP],
            shop_buy_and_use: [false; N_SHOP],
            pack_open: [false; N_PACKS],
            pack_pick: [false; MAX_PACK],
            select_bounds: [[0, 0]; 2],
            use_target_bounds: [[-1, -1]; MAX_CONS],
            card_x: [false; HAND_X5],
            card_forced_x: [false; HAND_X5],
            joker_sell_x: [false; JOK_X5],
            joker_move_x: [false; JOK_X5],
            consumable_sell_x: [false; CONS_X5],
            consumable_use_x: [false; CONS_X5],
            shop_buy_x: [false; VOUCH_X5],
            use_target_bounds_x: [[-1, -1]; CONS_X5],
            build: crate::build::BuildMask::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LastPlay {
    pub hand_name: &'static str,
    pub chips: f64,
    pub mult: f64,
    pub score: f64,
    pub dollars: f64,
    pub debuffed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct StepOut {
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub blind_cleared: bool,
    pub last_play: Option<LastPlay>,
}

// ---------------------------------------------------------------------------
// Seed handling
// ---------------------------------------------------------------------------

const SEED_CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

/// Deterministic int -> 8-char game seed (splitmix64 over a 36-charset).
pub fn seed_from_int(n: u64) -> String {
    let mut z = n;
    let mut next = || {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let mut s = String::with_capacity(8);
    let mut bits = next();
    for i in 0..8 {
        if i == 4 {
            bits = next();
        }
        s.push(SEED_CHARS[(bits % 36) as usize] as char);
        bits /= 36;
    }
    s
}

// ---------------------------------------------------------------------------
// Unlock-set sampling (domain randomization)
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit hash of the seed string (stable, non-zero).
pub(crate) fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h | 1
}

/// Deterministic per-(seed, mode) unlock-set: a length-`n` bool mask over the
/// `n` unlockable jokers (catalog::unlockable_joker_keys order). The env keeps
/// ZERO RNG state (ENV_SPEC non-negotiable #3): the sampling stream is derived
/// purely from the resolved 8-char game seed, so `reset(seed)` reproduces the
/// exact same unlock set — critical for the recorder/replay.
///
/// Derivation: FNV-1a(seed) seeds a splitmix64 stream. `Fresh`/`Full` ignore
/// the stream (all-false / all-true). `Random`: the first draw picks a branch
/// — fresh with prob `p_fresh`, full with prob `p_full`, else a "middle"
/// subset; the middle draws k ~ Uniform{0..=n} then a partial Fisher-Yates
/// selects k of the n unlockables uniformly. This hands the agent both
/// extremes AND the full continuum in between.
pub fn select_unlocks(
    seed: &str,
    mode: UnlockMode,
    p_fresh: f64,
    p_full: f64,
    n: usize,
) -> Vec<bool> {
    select_unlock_groups(seed, mode, p_fresh, p_full, &[n]).remove(0)
}

/// [`select_unlocks`] for several independent groups drawn from ONE stream:
/// group `g` has `ns[g]` entries. `Fresh` / `Full` return all-false / all-true
/// in every group. `Random`: the first draw picks the branch for all groups
/// (a fresh profile has nothing unlocked anywhere, a full profile everything),
/// the "middle" branch then draws, group after group, a count
/// k ~ Uniform{0..=n_g} and a partial Fisher-Yates subset of that size. The
/// FIRST group consumes exactly the draws `select_unlocks` always did, so a
/// one-group call returns the same bits as before and the jokers of an
/// episode do not change when a later group is added.
pub fn select_unlock_groups(
    seed: &str,
    mode: UnlockMode,
    p_fresh: f64,
    p_full: f64,
    ns: &[usize],
) -> Vec<Vec<bool>> {
    match mode {
        UnlockMode::Fresh => return ns.iter().map(|&n| vec![false; n]).collect(),
        UnlockMode::Full => return ns.iter().map(|&n| vec![true; n]).collect(),
        UnlockMode::Random => {}
    }
    let mut z = fnv1a(seed);
    let mut next = || {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    // Uniform [0,1) from the top 53 bits.
    let branch = (next() >> 11) as f64 / (1u64 << 53) as f64;
    if branch < p_fresh {
        return ns.iter().map(|&n| vec![false; n]).collect();
    }
    if branch < p_fresh + p_full {
        return ns.iter().map(|&n| vec![true; n]).collect();
    }
    let mut out = Vec::with_capacity(ns.len());
    for &n in ns {
        let k = (next() % (n as u64 + 1)) as usize;
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + (next() % (n - i) as u64) as usize;
            idx.swap(i, j);
        }
        let mut bits = vec![false; n];
        for &i in &idx[..k] {
            bits[i] = true;
        }
        out.push(bits);
    }
    out
}

// ---------------------------------------------------------------------------
// Skip tags the engine actually models
// ---------------------------------------------------------------------------

/// The skip tags whose effect the engine applies: all 24 since the tag pass
/// (`engine/src/game/tags.rs`). The env's skip mask (`mask_unmodeled_skips`)
/// and `env_spec()["MODELED_SKIP_TAGS"]` follow the engine's own list, so they
/// cannot drift from it.
pub use balatro_engine::game::MODELED_TAGS as MODELED_SKIP_TAGS;

pub fn skip_tag_modeled(key: &str) -> bool {
    balatro_engine::game::tag_is_modeled(key)
}

// ---------------------------------------------------------------------------
// Env core
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct EnvCore {
    pub game: Game,
    pub config: EnvConfig,
    pub steps: u32,
    pub done: bool,
    pub seed: String,
    pub episode: u64,
    /// Which unlockable jokers are available this episode (parallel to
    /// `catalog::unlockable_joker_keys`). Surfaced in the global vector.
    pub unlock_bits: Vec<bool>,
    /// Env revision 5: which of the 16 tier-2 vouchers are unlocked this
    /// episode (parallel to `catalog::unlockable_voucher_keys`). All false
    /// below revision 5 (the engine then runs on the joker unlocks alone).
    pub voucher_unlock_bits: Vec<bool>,
    /// Env revision 5: which of the 5 gated skip tags have their center
    /// discovered this episode (parallel to `catalog::discoverable_tag_centers`).
    pub tag_discovered_bits: Vec<bool>,
    /// Env revision 5: the hand cards discarded FACE DOWN this round (The Wheel
    /// / House / Mark / Fish deal them so). The player never saw them, and the
    /// real Run Info keeps them among the "remaining" cards until the round
    /// ends (`ability.wheel_flipped`), so the discard-pile composition leaves
    /// them out. Cleared when the discard pile empties (round end) and at reset.
    pub blind_discards: Vec<Card>,
    /// Reverse-curriculum: which rung this episode was seeded from (-1 = a
    /// normal reset, no injection). Set by the rung builders; surfaced in info
    /// so the trainer can bucket learning curves per rung. Purely a start-state
    /// tag — it never touches scoring/RNG.
    pub last_rung: i32,
    /// Number of CONSECUTIVE `move_joker` actions just taken (reset by any
    /// other action and on reset). Drives the move-budget mask and
    /// `g_pv[PV_JOKER_MOVES]`; part of clone_state / restore_state.
    pub joker_moves: u32,
    /// Revision 5: the reach swaps made since the last other action, as pairs of
    /// window-space slots `(outside, window)` in order (at most `REACH_MAX`).
    /// They define how the hand is shown to the policy (see [`HandPerm`]); any
    /// action other than a reach clears them (the hand is redealt, changed by a
    /// consumable, or the decision is over). Part of clone_state / restore_state.
    pub reach: Vec<(u8, u8)>,
    /// This episode's goal ante when one is configured (`goal_ante` / the
    /// `goal_mix` draw), `None` = the game's own `win_ante`. Read it through
    /// [`EnvCore::goal_ante`]. Drawn at reset from the episode seed.
    pub goal: Option<i32>,
    /// The challenge (index into `CHALLENGES`) this episode plays, `None` = a plain episode. Drawn at
    /// reset from the episode seed ([`EnvConfig::challenge_for`]). Part of the cloned state.
    pub challenge: Option<u8>,
    /// The goal ante's boss has fallen this episode (the episode's win, whether
    /// or not `endless` kept it running).
    pub goal_reached: bool,
    /// Deepest ante whose boss has been paid by `reward.post_goal_ante` this episode (0 = none).
    pub post_goal_paid: i32,
    /// `auto_order`: order-independent signature of the joker set the macro
    /// order was last computed for (0 = none yet). Not part of clone_state: a
    /// stale value only causes one redundant, idempotent macro search (ties
    /// resolve to the current order).
    pub order_sig: u64,
    /// `auto_order`: fingerprint of the slot ORDER we last left the jokers in.
    /// A different order with the same set means the engine shuffled them
    /// (Amber Acorn) and the macro order must be re-applied.
    pub order_fp: u64,
    /// `auto_order`: macro searches run this episode (diagnostics / tests).
    pub order_searches: u32,
    /// `auto_order`: ante at the last macro search. The macro objective uses
    /// hand levels, play counts and the deck list, which drift between
    /// joker-set changes, so it is refreshed once per ante as well.
    pub order_ante: i32,
    /// In-round tactician (None when `config.tactician` is None).
    pub tac: Option<Tactician>,
    /// Solver calls this episode: the per-env counter the solver seed derives
    /// from (with the episode seed), so runs are reproducible.
    pub tac_calls: u64,
    /// Tactician statistics, `TS_LEN` counters (persist across episodes; read
    /// and cleared by the caller).
    pub tac_stats: Vec<u64>,
    /// Tactician actions the validator rejected (the policy's action was kept).
    pub tac_rejects: u64,
    /// Build goals (`crate::build`): the episode's goal and its counters (default without the key).
    pub bs: crate::build::BuildState,
}

/// Order-DEPENDENT fingerprint of the joker slots.
fn joker_order_fp(g: &Game) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for j in &g.jokers {
        h = (h ^ j.sort_id).wrapping_mul(0x0000_0100_0000_01B3);
        h = (h ^ j.kind.key().len() as u64 ^ ((card_edition_id(j.edition) as u64) << 8))
            .wrapping_mul(0x0000_0100_0000_01B3);
    }
    h | 1
}

/// Order-independent signature of the joker SET (identity + edition), so the
/// macro order is recomputed exactly when the set changes.
fn joker_set_sig(g: &Game) -> u64 {
    let mut h = (g.jokers.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for j in &g.jokers {
        let mut x = j.sort_id ^ ((card_edition_id(j.edition) as u64) << 48);
        for b in j.kind.key().bytes() {
            x = (x ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        x ^= x >> 29;
        h = h.wrapping_add(x.wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1);
    }
    h | 1
}

fn a_positions(a: &Action) -> &[usize] {
    match a {
        Action::Play(p) | Action::Discard(p) => p,
        _ => &[],
    }
}

impl EnvCore {
    pub fn new(config: EnvConfig) -> EnvCore {
        let seed = seed_from_int(0);
        let mut e = EnvCore {
            game: Game::new_run(&seed),
            config,
            steps: 0,
            done: false,
            seed: seed.clone(),
            episode: 0,
            unlock_bits: vec![false; N_UNLOCKABLE],
            voucher_unlock_bits: vec![false; N_UNLOCKABLE_VOUCHERS],
            tag_discovered_bits: vec![false; N_DISCOVERABLE_TAGS],
            blind_discards: Vec::new(),
            last_rung: -1,
            joker_moves: 0,
            reach: Vec::new(),
            goal: None,
            challenge: None,
            goal_reached: false,
            post_goal_paid: 0,
            order_sig: 0,
            order_fp: 0,
            order_searches: 0,
            order_ante: 0,
            tac: None,
            tac_calls: 0,
            tac_stats: Vec::new(),
            tac_rejects: 0,
            bs: Default::default(),
        };
        e.tac = e.config.tactician.map(|kind| {
            Tactician::new(TacticsConfig {
                kind,
                k_worlds: e.config.tactician_k.max(1),
                ..TacticsConfig::default()
            })
        });
        if e.tac.is_some() {
            e.tac_stats = vec![0; TS_LEN];
        }
        e.reset(&seed);
        e.episode = 0;
        e
    }

    pub fn reset(&mut self, seed: &str) {
        self.seed = seed.to_string();
        let keys = catalog::unlockable_joker_keys();
        let v5 = self.config.is_v5();
        let vkeys = catalog::unlockable_voucher_keys();
        let tcenters = catalog::discoverable_tag_centers();
        // One stream, three groups: the joker bits are the ones the env always
        // drew (`select_unlock_groups` keeps group 0 bit-identical); the tier-2
        // voucher and discovered-tag groups only exist from revision 5.
        let mut groups = select_unlock_groups(
            seed,
            self.config.unlock_mode,
            self.config.unlock_p_fresh,
            self.config.unlock_p_full,
            &[keys.len(), vkeys.len(), tcenters.len()],
        );
        let tag_bits = groups.pop().unwrap();
        let voucher_bits = groups.pop().unwrap();
        let bits = groups.pop().unwrap();
        let mut extra: HashSet<String> = keys
            .iter()
            .zip(bits.iter())
            .filter(|(_, &b)| b)
            .map(|(&k, _)| k.to_string())
            .collect();
        let mut discovered: HashSet<String> = HashSet::new();
        if v5 {
            extra.extend(
                vkeys
                    .iter()
                    .zip(voucher_bits.iter())
                    .filter(|(_, &b)| b)
                    .map(|(&k, _)| k.to_string()),
            );
            discovered.extend(
                tcenters
                    .iter()
                    .zip(tag_bits.iter())
                    .filter(|(_, &b)| b)
                    .map(|(&k, _)| k.to_string()),
            );
            self.voucher_unlock_bits = voucher_bits;
            self.tag_discovered_bits = tag_bits;
        } else {
            self.voucher_unlock_bits = vec![false; vkeys.len()];
            self.tag_discovered_bits = vec![false; tcenters.len()];
        }
        self.blind_discards.clear();
        self.unlock_bits = bits;
        // `unlocked_extra` passes each key the pool `unlocked ~= false` gate,
        // injected before the start_run item draws (the real game applies
        // meta.jkr unlocks to P_CENTERS at boot). Empty set == fresh profile,
        // identical to the old `Game::new_run(seed)`.
        let stake = match &self.config.stake_mix {
            Some(w) => 1 + mix_choice(seed, MIX_SALT_STAKE, w) as u8,
            None => self.config.stake,
        };
        let deck = match &self.config.deck_mix {
            Some(w) => mix_choice(seed, MIX_SALT_DECK, w) as u8,
            None => self.config.deck,
        };
        let kit = self.config.start_kit.as_ref().and_then(|c| c.kit_for(seed, deck));
        // A challenge episode is what the game's challenge menu starts: stake 1, the Challenge Deck and
        // the challenge's own kit, whatever `stake_mix` / `deck_mix` / `start_kit` drew above. It still
        // takes the profile (`extra`, `discovered`) and a forced boss like any other episode.
        self.challenge = self.config.challenge_for(seed);
        self.game = if let Some(ci) = self.challenge {
            Game::new_run_challenge_cfg(
                &balatro_engine::challenge::CHALLENGES[ci as usize],
                seed,
                self.config.force_boss.as_deref(),
                extra,
                discovered,
                1,
            )
        } else if v5 {
            Game::new_run_profile_deck(
                seed,
                self.config.force_boss.as_deref(),
                extra,
                discovered,
                stake,
                deck,
                kit.as_ref(),
            )
        } else {
            match &kit {
                Some(k) => Game::new_run_kit(seed, self.config.force_boss.as_deref(), extra, stake, deck, k),
                None => Game::new_run_deck_staked(
                    seed,
                    self.config.force_boss.as_deref(),
                    extra,
                    stake,
                    deck,
                ),
            }
        };
        // The exact preview mirrors the play mask: revision 5 has no Psychic steer.
        self.game.psychic_steer = !v5;
        self.goal = match &self.config.goal_mix {
            Some(m) => Some(mix_goal(seed, m)),
            None => self.config.goal_ante,
        };
        self.goal_reached = false;
        self.post_goal_paid = 0;
        self.steps = 0;
        self.done = false;
        self.episode += 1;
        self.last_rung = -1;
        self.joker_moves = 0;
        self.reach.clear();
        self.order_sig = 0;
        self.order_fp = 0;
        self.order_searches = 0;
        self.order_ante = 0;
        self.tac_calls = 0;
        // Build goals: drawn from the seed with their own salt, after everything above.
        self.build_reset();
    }

    /// The episode's goal ante G: the boss of ante G ends the episode with the
    /// win bonus (unless `endless`), progress reward and the horizon
    /// observation columns scale with `ante / G`. Without a configured goal it
    /// is the game's `win_ante` (8, or the horizon of a start rung).
    #[inline]
    pub fn goal_ante(&self) -> i32 {
        self.goal.unwrap_or(self.game.win_ante)
    }

    /// The tactician's replacement for the policy's play / discard `a`, or
    /// `None` to keep `a`. Also records the statistics (module docs of
    /// `TS_*`). `m` = the masks of the current state.
    fn tactician_override(&mut self, a: &Action, m: &Masks) -> Option<Action> {
        let shadow = self.config.tactician_shadow;
        let scope = if shadow { Scope::Hand } else { self.config.tactician_scope };
        let is_play = match a {
            Action::Play(_) => true,
            Action::Discard(_) => false,
            _ => return None,
        };
        if self.game.state != State::SelectingHand || (scope == Scope::Plays && !is_play) {
            return None;
        }
        if self.config.tactician_max_ante > 0 && self.game.ante > self.config.tactician_max_ante {
            return None;
        }
        let seed = {
            let mut z = fnv1a(&self.seed) ^ self.tac_calls.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            self.tac_calls += 1;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let t0 = std::time::Instant::now();
        let tac = self.tac.as_mut()?;
        let dec = tac.decide(&self.game, seed, scope);
        let in_cands = if shadow {
            let mut pos = match a {
                Action::Play(p) | Action::Discard(p) => p.clone(),
                _ => unreachable!(),
            };
            pos.sort_unstable();
            let want = if is_play { Choice::Play(pos) } else { Choice::Discard(pos) };
            tac.candidate_set(&self.game, seed, Scope::Hand).contains(&want)
        } else {
            false
        };
        let ns = t0.elapsed().as_nanos() as u64;
        let g = &self.game;
        let idx = ((g.hands_left.min(5) as usize) * TS_DISCARDS + g.discards_left.min(5) as usize) * TS_FIELDS;
        let st = &mut self.tac_stats[idx..idx + TS_FIELDS];
        st[TSF_N] += 1;
        st[TSF_NS] += ns;
        st[TSF_POL_PLAY] += is_play as u64;
        st[TSF_IN_CANDS] += in_cands as u64;
        let Some(d) = dec else {
            st[TSF_NONE] += 1;
            return None;
        };
        if shadow {
            use balatro_engine::preview::PreviewMode;
            let all = self.game.preview_subsets();
            let best = all.iter().filter(|p| p.valid).map(|p| p.score).fold(0.0f64, f64::max);
            let st = &mut self.tac_stats[idx..idx + TS_FIELDS];
            let mut pol_mask = None;
            if is_play {
                let pp = self.game.preview_play(a_positions(a), PreviewMode::LuckFree);
                st[TSF_NET_BEST] += (pp.valid && pp.score >= best) as u64;
                st[TSF_NET_LESS] += (!pp.valid || pp.score < best) as u64;
                pol_mask = Some(pp.scoring_mask);
            }
            if let Choice::Play(p) = &d.choice {
                let sp = self.game.preview_play(p, PreviewMode::LuckFree);
                st[TSF_SOL_LESS] += (!sp.valid || sp.score < best) as u64;
                if pol_mask == Some(sp.scoring_mask) {
                    st[TSF_SAME_SCORING] += 1;
                }
            }
        }
        let st = &mut self.tac_stats[idx..idx + TS_FIELDS];
        st[TSF_TAC_PLAY] += d.choice.is_play() as u64;
        st[TSF_TYPE_AGREE] += (d.choice.is_play() == is_play) as u64;
        st[TSF_SHORTCUT] += d.shortcut as u64;
        st[TSF_SIMS] += d.n_sims as u64;
        st[TSF_CANDS] += d.n_candidates as u64;
        let mut pos_a = match a {
            Action::Play(p) | Action::Discard(p) => p.clone(),
            _ => unreachable!(),
        };
        pos_a.sort_unstable();
        let same = d.choice.is_play() == is_play && d.choice.positions() == pos_a.as_slice();
        st[TSF_SUBSET_AGREE] += same as u64;
        if shadow || same {
            return None;
        }
        let new = match d.choice {
            Choice::Play(p) => Action::Play(p),
            Choice::Discard(p) => Action::Discard(p),
        };
        if self.validate_with(&new, m).is_err() {
            self.tac_rejects += 1;
            return None;
        }
        self.tac_stats[idx + TSF_OVERRIDDEN] += 1;
        Some(new)
    }

    /// `auto_order`: let the engine arrange the jokers after action `a`.
    /// Runs before the post-step obs / masks / preview are built, so the agent
    /// always sees (and scores under) the arranged board.
    fn auto_order_after(&mut self, a: &Action) {
        let g = &self.game;
        if g.state == State::GameOver || g.jokers.len() < 2 {
            self.order_sig = 0;
            self.order_fp = 0;
            return;
        }
        let sig = joker_set_sig(g);
        if matches!(a, Action::MoveJoker(..)) {
            // The agent's own Dagger-victim choice stands until the set changes.
            self.order_sig = sig;
            self.order_fp = joker_order_fp(g);
        } else if sig != self.order_sig
            || joker_order_fp(g) != self.order_fp
            || g.ante != self.order_ante
        {
            // New joker set, the engine shuffled the slots (Amber Acorn), or a
            // new ante (levels / deck have drifted).
            self.order_ante = g.ante;
            self.order_searches += 1;
            if let Some(c) = self.game.best_joker_order_macro_with(AUTO_ORDER_EXHAUSTIVE) {
                if c.changed {
                    self.game.apply_joker_order(&c.order);
                }
            }
            self.order_sig = sig;
            self.order_fp = joker_order_fp(&self.game);
        }
        // Copy jokers: which joker Blueprint / Brainstorm should copy depends
        // on the hand in view.
        if self.game.state == State::SelectingHand && self.game.joker_order_hand_dependent() {
            if let Some(c) = self.game.best_joker_order_for_hand_with(AUTO_ORDER_EXHAUSTIVE) {
                if c.changed {
                    self.game.apply_joker_order(&c.order);
                    self.order_fp = joker_order_fp(&self.game);
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // Reverse-curriculum start-state builders
    //
    // These OVERWRITE the current game's jokers/hand/deck with a constructed
    // set-up so a rollout can START from (near) a completed exponential engine
    // and experience its OUTCOME-only payoff (a high-ante blind wall converts
    // "score enough" into the binary outcome "cleared the blind"). Every
    // injected card/joker is an ordinary engine-representable object — a fully
    // reachable real-game state — so these SEED a start state only; scoring and
    // RNG are untouched. Fidelity intact (docs/GOLD_WALL_FINDINGS.md).
    // -----------------------------------------------------------------

    /// Build one engine-normal Card from (rank 2..=14, enhancement, suit),
    /// assigning a fresh sort_id / unique_val from the run counter.
    fn build_card(&mut self, rank: i32, enh: &str, suit: &str) -> Result<Card, String> {
        let suit = match suit.to_lowercase().as_str() {
            "spades" | "s" => Suit::Spades,
            "hearts" | "h" => Suit::Hearts,
            "clubs" | "c" => Suit::Clubs,
            "diamonds" | "d" => Suit::Diamonds,
            other => return Err(format!("bad suit {other:?}")),
        };
        let enhancement = match enh.to_lowercase().as_str() {
            "none" | "" => Enhancement::None,
            "bonus" => Enhancement::Bonus,
            "mult" => Enhancement::Mult,
            "wild" => Enhancement::Wild,
            "glass" => Enhancement::Glass,
            "steel" => Enhancement::Steel,
            "stone" => Enhancement::Stone,
            "gold" => Enhancement::Gold,
            "lucky" => Enhancement::Lucky,
            other => return Err(format!("bad enhancement {other:?}")),
        };
        let g = &mut self.game;
        let mut c = Card::new(rank, suit);
        c.enhancement = enhancement;
        g.next_card_index += 1;
        c.sort_id = g.next_card_index;
        c.unique_val = 1.0 - g.next_card_index as f64 / 1603301.0;
        Ok(c)
    }

    /// Overwrite the joker row (+ parallel meta) with `jokers`, in order.
    pub fn set_jokers(&mut self, jokers: &[String]) -> Result<(), String> {
        use balatro_engine::game::JokerMeta;
        use balatro_engine::item_gen::center_cost;
        use balatro_engine::jokers::Joker;
        let g = &mut self.game;
        g.jokers.clear();
        g.joker_meta.clear();
        for key in jokers {
            let mut j = Joker::by_key(key).ok_or_else(|| format!("unknown joker key {key:?}"))?;
            // Crafted jokers are constructed in list order (creation order).
            j.sort_id = g.item_ctx.next_seq();
            g.joker_meta.push(JokerMeta {
                key: key.clone(),
                base_cost: center_cost(key),
                edition: None,
                extra_value: 0.0,
                placeholder: false,
            });
            g.jokers.push(j);
        }
        Ok(())
    }

    /// Overwrite the owned-consumable area with `keys` (each an engine-normal
    /// consumable center, e.g. `c_chariot`), raising `consumable_slots` to at
    /// least hold them. Reachable real-game inventory (Crystal Ball vouchers /
    /// negative consumables raise slots) — seeds a start state only; the
    /// consumables' EFFECTS are unchanged, so using them scores identically.
    pub fn set_consumables(&mut self, keys: &[String]) -> Result<(), String> {
        use balatro_engine::game::OwnedConsumable;
        let g = &mut self.game;
        g.consumables.clear();
        for key in keys {
            if cons::consumable_set(key).is_none() {
                return Err(format!("unknown consumable key {key:?}"));
            }
            let sort_id = g.item_ctx.next_seq();
            g.consumables.push(OwnedConsumable {
                key: key.clone(),
                negative: false,
                extra_value: 0.0,
                sort_id,
            });
        }
        if g.consumables.len() > g.consumable_slots {
            g.consumable_slots = g.consumables.len();
        }
        Ok(())
    }

    /// Seed planet hand-levels (e.g. [("Flush", 12)]). Uses the engine's
    /// closed-form `level_up` (scoring.rs) from the current level, so the
    /// chips/mult are exactly what real play would produce — a reachable state
    /// (planets level hands in the real game). Seeds a start state only;
    /// scoring is unchanged. Enables the deck-adaptive bridge (planet-leveled
    /// generic engine, docs/FROMSCRATCH_BRIDGE_DESIGN.md).
    pub fn set_hand_levels(&mut self, levels: &[(String, i32)]) -> Result<(), String> {
        use balatro_engine::hand_eval::HAND_TYPES;
        for (name, lvl) in levels {
            let ht = HAND_TYPES
                .iter()
                .copied()
                .find(|h| h.name().eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("unknown hand type {name:?}"))?;
            let cur = self.game.levels.get(ht).level as i32;
            self.game.levels.level_up(ht, *lvl - cur);
        }
        Ok(())
    }

    /// Rescale the CURRENT blind's chip requirement to `ante` (kind & mult
    /// unchanged) so a seeded setup can face a high wall. blind.lua:107.
    fn rescale_blind_to_ante(&mut self, ante: i32) {
        let g = &mut self.game;
        g.ante = ante;
        let (scaling, ante_scaling) = (g.scaling, g.ante_scaling);
        if let Some(bl) = g.blind.as_mut() {
            bl.chips = balatro_engine::game::get_blind_amount(ante, scaling)
                * bl.mult
                * ante_scaling as f64;
        }
    }

    /// Test / research builder: from a fresh BlindSelect, start the ante's BOSS
    /// round with `boss` (a content key such as `bl_final_bell`) and a
    /// `hand_size`-card hand (the hand-window tests need hands past the window
    /// without owning Juggler / Paint Brush). A start state only: scoring and
    /// every rule are the engine's own.
    pub fn build_boss_round(&mut self, boss: &str, hand_size: i64) -> Result<(), String> {
        if self.game.state != State::BlindSelect {
            return Err("build_boss_round needs a fresh BlindSelect state".into());
        }
        if !content::BLINDS.iter().any(|b| b.key == boss && b.boss) {
            return Err(format!("unknown boss blind key {boss:?}"));
        }
        let g = &mut self.game;
        g.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Select];
        g.blind_on_deck = BlindKind::Boss;
        g.boss = boss.to_string();
        g.hand_size = hand_size;
        self.step(&Action::SelectBlind).map(|_| ())
    }

    /// R0/R1 builder: the game must already be in SelectingHand (caller ran
    /// select_blind). Sets the jokers, optionally the held hand, and optionally
    /// rescales the on-deck blind to a high ante. `rung` tags the episode.
    pub fn build_hand_rung(
        &mut self,
        jokers: &[String],
        hand: &[(i32, String, String)],
        consumables: &[String],
        levels: &[(String, i32)],
        ante: Option<i32>,
        wall: Option<f64>,
        rung: i32,
    ) -> Result<(), String> {
        self.set_jokers(jokers)?;
        if !levels.is_empty() {
            self.set_hand_levels(levels)?;
        }
        if !hand.is_empty() {
            let mut cards = Vec::with_capacity(hand.len());
            for (r, e, s) in hand {
                cards.push(self.build_card(*r, e, s)?);
            }
            self.game.hand = cards;
        }
        // R3 (deck-conversion): seed the tarots (e.g. c_chariot) the agent must
        // USE to Steel-convert held cards before the engine fires against the
        // wall. Consumables are owned inventory; using them is normal play.
        if !consumables.is_empty() {
            self.set_consumables(consumables)?;
        }
        if let Some(a) = ante {
            self.rescale_blind_to_ante(a);
        }
        // Optional exact wall override (chips the seeded blind requires). The
        // ante rescale quantises to integer antes (2.2e6 -> 2.9e7 between ante
        // 10/11); an explicit wall places it precisely between the raw-held
        // ceiling and the converted-engine score so ONLY conversion clears.
        // Still just a start-state property (the blind faced) — scoring intact.
        if let Some(w) = wall {
            if let Some(bl) = self.game.blind.as_mut() {
                bl.chips = w;
            }
        }
        self.last_rung = rung;
        Ok(())
    }

    /// R2 builder (acquire-a-piece): seed a SHOP state holding the missing
    /// joker(s), with the run's deck pre-converted, `dollars` to spend, and a
    /// benign Boss on deck at a high ante. The agent must BUY the piece, end
    /// the shop, face the (un-skippable) boss and play the seeded deck. Call
    /// on a freshly reset env (BlindSelect); it drives the state to Shop.
    pub fn build_shop_rung(
        &mut self,
        jokers: &[String],
        deck: &[(i32, String, String)],
        shop_jokers: &[String],
        ante: i32,
        dollars: f64,
        boss: &str,
        rung: i32,
    ) -> Result<(), String> {
        use balatro_engine::game::{BlindKind, BlindState};
        use balatro_engine::item_gen::{center_cost, GenCard, ShopState};
        use balatro_engine::jokers::Joker;
        self.set_jokers(jokers)?;
        if !deck.is_empty() {
            let mut cards = Vec::with_capacity(deck.len());
            for (r, e, s) in deck {
                cards.push(self.build_card(*r, e, s)?);
            }
            self.game.deck.cards = cards;
            self.game.hand.clear();
            self.game.discard_pile.clear();
        }
        let mut shop = ShopState::default();
        for key in shop_jokers {
            if Joker::by_key(key).is_none() {
                return Err(format!("unknown shop joker key {key:?}"));
            }
            let seq = self.game.item_ctx.next_seq();
            shop.jokers.push(GenCard {
                center_key: key.clone(),
                front_key: None,
                edition: None,
                cost: center_cost(key),
                todo_pick: None,
                eternal: false,
                perishable: false,
                rental: false,
                seq,
                couponed: false,
            });
        }
        let g = &mut self.game;
        g.dollars = dollars;
        g.ante = ante;
        g.boss = boss.to_string();
        // Small + Big already cleared, Boss pending: end_shop -> BlindSelect
        // leaves the (un-skippable) Boss on deck, forcing the acquisition play.
        g.blind_states = [
            BlindState::Defeated,
            BlindState::Defeated,
            BlindState::Upcoming,
        ];
        g.blind_on_deck = BlindKind::Boss;
        g.blind = None;
        g.shop = Some(shop);
        g.state = State::Shop;
        self.last_rung = rung;
        Ok(())
    }

    /// Multi-ante reverse-curriculum builder ("start" rung): seed a normal
    /// BlindSelect at `ante` with a (partial) engine — jokers, deck,
    /// consumables, dollars — and set `win_ante` (the horizon). Unlike
    /// build_shop_rung (a single boss round) this leaves the FULL small/big/
    /// boss progression ahead, so the agent must survive several NATURAL blinds
    /// (and their natural RNG shops) up to the high-ante wall — composing
    /// early-round survival with building/maintaining the engine over multiple
    /// rounds. Call on a freshly reset env (BlindSelect ante 1). Every injected
    /// object is engine-normal and the natural progression is untouched, so
    /// this only SEEDS a start state — scoring/RNG intact.
    pub fn build_start_rung(
        &mut self,
        jokers: &[String],
        deck: &[(i32, String, String)],
        consumables: &[String],
        levels: &[(String, i32)],
        ante: i32,
        win_ante: i32,
        dollars: f64,
        boss: &str,
        rung: i32,
    ) -> Result<(), String> {
        self.set_jokers(jokers)?;
        if !levels.is_empty() {
            self.set_hand_levels(levels)?;
        }
        if !deck.is_empty() {
            let mut cards = Vec::with_capacity(deck.len());
            for (r, e, s) in deck {
                cards.push(self.build_card(*r, e, s)?);
            }
            self.game.deck.cards = cards;
            self.game.hand.clear();
            self.game.discard_pile.clear();
        }
        if !consumables.is_empty() {
            self.set_consumables(consumables)?;
        }
        let g = &mut self.game;
        g.dollars = dollars;
        g.ante = ante;
        g.item_ctx.ante = ante as i64;
        g.win_ante = win_ante;
        g.boss = boss.to_string();
        // Fresh BlindSelect at `ante`: Small on deck, normal small/big/boss
        // progression ahead. Subsequent antes regenerate their own bosses via
        // reset_blinds, giving realistic per-ante debuff variety.
        g.blind_states = [
            BlindState::Select,
            BlindState::Upcoming,
            BlindState::Upcoming,
        ];
        g.blind_on_deck = BlindKind::Small;
        g.blind = None;
        g.shop = None;
        g.state = State::BlindSelect;
        self.last_rung = rung;
        Ok(())
    }

    /// The unlockable jokers available this episode (for info / debug).
    pub fn unlocked_keys(&self) -> Vec<&'static str> {
        catalog::unlockable_joker_keys()
            .iter()
            .zip(self.unlock_bits.iter())
            .filter(|(_, &b)| b)
            .map(|(&k, _)| k)
            .collect()
    }

    /// The tier-2 vouchers unlocked this episode (revision 5; empty below it).
    pub fn unlocked_voucher_keys(&self) -> Vec<&'static str> {
        catalog::unlockable_voucher_keys()
            .iter()
            .zip(self.voucher_unlock_bits.iter())
            .filter(|(_, &b)| b)
            .map(|(&k, _)| k)
            .collect()
    }

    /// The gated-tag centers discovered this episode (revision 5; empty below it).
    pub fn discovered_tag_centers(&self) -> Vec<&'static str> {
        catalog::discoverable_tag_centers()
            .into_iter()
            .zip(self.tag_discovered_bits.iter())
            .filter(|(_, &b)| b)
            .map(|(k, _)| k)
            .collect()
    }

    /// UI_definitions.lua:1441-1444 (private in the engine; recomputed from
    /// the public blind_states).
    pub fn blind_on_deck(&self) -> BlindKind {
        let live = |s: BlindState| {
            s != BlindState::Defeated && s != BlindState::Skipped && s != BlindState::Hide
        };
        if live(self.game.blind_states[0]) {
            BlindKind::Small
        } else if live(self.game.blind_states[1]) {
            BlindKind::Big
        } else {
            BlindKind::Boss
        }
    }

    fn in_hand_select(&self) -> bool {
        match self.game.state {
            State::SelectingHand => true,
            State::PackOpen => matches!(
                self.game.pack.as_ref().map(|p| p.kind),
                Some("Arcana") | Some("Spectral") | Some("Celestial")
            ),
            _ => false,
        }
    }

    /// Hand tokens / mask entries the revision shows: 16 (revisions 3 and 4), 32 (revision 5).
    #[inline]
    pub fn hand_cap(&self) -> usize {
        if self.config.is_v5() { MAX_HAND_R5 } else { MAX_HAND }
    }

    /// Joker slots the observation and masks address (10, or 16 at revision 5).
    #[inline]
    pub fn joker_cap(&self) -> usize {
        if self.config.is_v5() { MAX_JOKERS_R5 } else { MAX_JOKERS }
    }

    /// Consumable slots the observation and masks address (4, or 8 at revision 5).
    #[inline]
    pub fn cons_cap(&self) -> usize {
        if self.config.is_v5() { MAX_CONS_R5 } else { MAX_CONS }
    }

    /// Voucher-Tag vouchers the observation shows (2, or 8 at revision 5).
    #[inline]
    pub fn voucher_cap(&self) -> usize {
        if self.config.is_v5() { MAX_EXTRA_VOUCHERS_R5 } else { N_EXTRA_VOUCHER_ROWS }
    }

    fn hand_len(&self) -> usize {
        self.game.hand.len().min(self.hand_cap())
    }

    /// The window permutation of the current state ([`HandPerm`]).
    #[inline]
    pub fn hand_perm(&self) -> HandPerm {
        HandPerm::of_game_with_reach(&self.game, self.hand_cap(), &self.reach)
    }

    /// Hand cards outside the play window in the current arrangement (revision 5
    /// shows them as tokens past the window; 0 for hands of at most `HAND_WINDOW`).
    #[inline]
    pub fn cards_outside_window(&self) -> usize {
        self.hand_len().saturating_sub(HAND_WINDOW)
    }

    /// Window-slot targets -> real positions: ascending, except The Death
    /// whose click order is kept (`apply` seats it when `ordered_targets` is on:
    /// the LAST target is copied onto the first; otherwise the engine copies the
    /// card at the higher hand slot).
    fn map_targets(&self, perm: &HandPerm, t: Vec<usize>, keep_order: bool) -> Vec<usize> {
        let mut v: Vec<usize> = t.iter().map(|&k| perm.map(k)).collect();
        if !keep_order {
            v.sort_unstable();
        }
        v
    }

    /// `masks()` in window slots: what the policy is shown.
    pub fn obs_masks(&self) -> Masks {
        self.masks().obs_space(self.hand_perm())
    }

    /// Translate an action whose hand indices are WINDOW slots (a policy /
    /// `a_sub` action) into the engine's real hand positions, in the current
    /// state. Play / discard sets come back ascending; consumable and pack
    /// target lists keep their order (The Death's click order is honoured with
    /// `ordered_targets`).
    pub fn action_from_window(&self, a: Action) -> Action {
        let perm = self.hand_perm();
        if perm.is_identity() {
            return a;
        }
        match a {
            Action::Play(p) => Action::Play(perm.real_sorted(&p)),
            Action::Discard(p) => Action::Discard(perm.real_sorted(&p)),
            Action::UseConsumable(i, t) => {
                let death = self.game.consumables.get(i).is_some_and(|c| c.key == "c_death");
                Action::UseConsumable(i, self.map_targets(&perm, t, death))
            }
            Action::PickPackCard(i, t) => {
                let death = self
                    .game
                    .pack
                    .as_ref()
                    .and_then(|p| p.cards.get(i))
                    .is_some_and(|it| it.card.center_key == "c_death");
                Action::PickPackCard(i, self.map_targets(&perm, t, death))
            }
            other => other,
        }
    }

    /// The inverse of [`EnvCore::action_from_window`]: an action in REAL hand
    /// positions (`legal_actions()`, the tactician, a recorded game) as the
    /// WINDOW slots the policy interface uses ([`HandPerm::unmap`]); play /
    /// discard sets are returned ascending, target lists keep their order.
    pub fn action_to_window(&self, a: Action) -> Action {
        let perm = self.hand_perm();
        if perm.is_identity() {
            return a;
        }
        match a {
            Action::Play(p) => Action::Play(perm.window_sorted(&p)),
            Action::Discard(p) => Action::Discard(perm.window_sorted(&p)),
            Action::UseConsumable(i, t) => {
                Action::UseConsumable(i, t.iter().map(|&r| perm.unmap(r)).collect())
            }
            Action::PickPackCard(i, t) => {
                Action::PickPackCard(i, t.iter().map(|&r| perm.unmap(r)).collect())
            }
            other => other,
        }
    }

    /// Is the consumable key usable right now with SOME target set?
    /// Returns (min_targets, max_targets); (0,0) = untargeted.
    /// `in_area` = the card sits in the inventory (its own slot frees up).
    fn consumable_usable(&self, key: &str, in_area: bool) -> Option<(usize, usize)> {
        let g = &self.game;
        let hand_n = self.hand_len();
        let jn = g.jokers.len();
        let editionless = g.jokers.iter().filter(|j| j.edition.is_none()).count();
        let slots_free = in_area || g.consumables.len() < g.consumable_slots;
        let ihs = self.in_hand_select();
        if cons::check_use_blocked(key, jn, g.joker_slots) {
            return None;
        }
        if key == "c_hermit"
            || key == "c_temperance"
            || key == "c_black_hole"
            || cons::planet_hand(key).is_some()
        {
            return Some((0, 0));
        }
        match key {
            "c_wheel_of_fortune" | "c_ectoplasm" | "c_hex" => {
                return (editionless > 0).then_some((0, 0));
            }
            "c_ankh" => return (jn >= 1 && g.joker_slots > 1).then_some((0, 0)),
            "c_aura" => {
                // Aura needs ONE highlighted card without an edition
                // (card.lua:1545). Below revision 5 only a face-up editionless
                // card counts; in the real game a face-down card can be picked
                // too (its edition is hidden, so it may be a valid target), and
                // revision 5 allows it (see `aura_blind_miss`).
                let v5 = self.config.is_v5();
                let ok = ihs
                    && g.hand.iter().take(self.hand_cap()).any(|c| {
                        if v5 {
                            c.face_down || c.edition.is_none()
                        } else {
                            c.edition.is_none() && !c.face_down
                        }
                    });
                return ok.then_some((1, 1));
            }
            "c_emperor" | "c_high_priestess" => return slots_free.then_some((0, 0)),
            "c_fool" => {
                let ok = slots_free
                    && g.last_tarot_planet.as_deref().is_some_and(|k| k != "c_fool");
                return ok.then_some((0, 0));
            }
            "c_judgement" | "c_soul" | "c_wraith" => {
                return ((jn as i64) < g.joker_slots).then_some((0, 0));
            }
            _ => {}
        }
        if ihs {
            if let Some((max, min)) = cons::highlight_limits(key) {
                return (hand_n >= min).then_some((min, max.min(hand_n)));
            }
            if matches!(
                key,
                "c_familiar" | "c_grim" | "c_incantation" | "c_immolate" | "c_sigil" | "c_ouija"
            ) {
                return (hand_n > 1).then_some((0, 0));
            }
        }
        None
    }

    fn can_afford(&self, cost: i64) -> bool {
        !(cost as f64 > self.game.dollars - self.game.bankrupt_at && cost > 0)
    }

    fn shop_card_buyable(&self, card: &GenCard) -> bool {
        if !self.can_afford(card.cost) {
            return false;
        }
        let g = &self.game;
        match center_set(&card.center_key).unwrap_or("Default") {
            "Joker" => {
                let neg = card.edition == Some(GenEdition::Negative);
                (g.jokers.len() as i64) < g.joker_slots + i64::from(neg)
            }
            "Tarot" | "Planet" | "Spectral" => g.consumables.len() < g.consumable_slots,
            "Enhanced" => true,
            _ => card.center_key == "c_base",
        }
    }

    // -----------------------------------------------------------------
    // Masks
    // -----------------------------------------------------------------

    pub fn masks(&self) -> Masks {
        let mut m = Masks::default();
        let g = &self.game;
        if self.done || g.state == State::GameOver {
            return m;
        }
        let hand_n = self.hand_len();
        let ihs = self.in_hand_select();

        // Hand card selectability + forced (Cerulean Bell).
        for i in 0..hand_n {
            m.set_card(i, ihs, g.hand[i].forced_selection);
        }
        let forced_n = (0..hand_n).filter(|&i| m.card_forced_at(i)).count() as i32;

        // Anytime actions (legal outside GameOver).
        let jn = g.jokers.len().min(self.joker_cap());
        for i in 0..jn {
            let ok = i < g.joker_meta.len() && !g.jokers[i].eternal;
            // A PINNED joker (challenge On a Knife's Edge) cannot be dragged: the joker area sorts it
            // back to the left at once (cardarea.lua:528), so it is no source of a move.
            let movable = !g.jokers[i].pinned;
            if i < MAX_JOKERS {
                m.joker_sell[i] = ok;
                m.joker_move[i] = movable;
            } else {
                m.joker_sell_x[i - MAX_JOKERS] = ok;
                m.joker_move_x[i - MAX_JOKERS] = movable;
            }
        }
        m.action_type[A_SELL_JOKER] = m.any_joker_sell();
        m.action_type[A_MOVE_JOKER] = jn >= 2 && jn - g.pinned_count().min(jn) >= 2;
        // MOVE BUDGET: after `move_budget` consecutive move_joker actions the
        // move is illegal until any other action resets the counter (0 = always
        // illegal, negative = unlimited). The mask is a function of the
        // observation (g_pv[PV_JOKER_MOVES]).
        let b = if self.config.auto_order {
            // engine-ordered jokers: the only order decision left to the agent
            // is the Ceremonial Dagger's right neighbour.
            if g.jokers.iter().any(|j| j.kind.key() == "j_ceremonial") {
                2
            } else {
                0
            }
        } else {
            self.config.move_budget
        };
        if b >= 0 && self.joker_moves as i64 >= b as i64 {
            m.joker_move = [false; MAX_JOKERS];
            m.joker_move_x = [false; JOK_X5];
            m.action_type[A_MOVE_JOKER] = false;
        }
        let cn = g.consumables.len().min(self.cons_cap());
        for i in 0..cn {
            let (usable, bounds) = match self.consumable_usable(&g.consumables[i].key, true) {
                Some((lo, hi)) => (true, [lo as i32, hi as i32]),
                None => (false, [-1, -1]),
            };
            if i < MAX_CONS {
                m.consumable_sell[i] = true;
                m.consumable_use[i] = usable;
                m.use_target_bounds[i] = bounds;
            } else {
                m.consumable_sell_x[i - MAX_CONS] = true;
                m.consumable_use_x[i - MAX_CONS] = usable;
                m.use_target_bounds_x[i - MAX_CONS] = bounds;
            }
        }
        m.action_type[A_SELL_CONSUMABLE] = cn > 0;
        m.action_type[A_USE_CONSUMABLE] = m.any_consumable_use();

        match g.state {
            State::BlindSelect => {
                m.action_type[A_SELECT_BLIND] = true;
                // The Reroll Boss button (Director's Cut once per ante, Retcon
                // unlimited, $10): the engine's own predicate, parity-tested
                // against button_callbacks.lua:2784-2798.
                m.action_type[A_REROLL_BOSS] = self.config.is_v5() && g.can_reroll_boss();
                // Skipping pays out the offered tag; `mask_unmodeled_skips` masks
                // it when the engine cannot apply that tag's effect. All 24 tags
                // are modeled now, so this never bites.
                let on_deck = self.blind_on_deck();
                m.action_type[A_SKIP_BLIND] = on_deck != BlindKind::Boss
                    && (!self.config.mask_unmodeled_skips
                        || skip_tag_modeled(match on_deck {
                            BlindKind::Small => &g.tag_small,
                            _ => &g.tag_big,
                        }));
            }
            State::SelectingHand => {
                if hand_n > 0 {
                    m.action_type[A_PLAY] = true;
                    let mut lo = 1i32.max(forced_n);
                    let hi = 5.min(hand_n) as i32;
                    // The Psychic: plays under h_size_ge score 0; steer the
                    // policy to legal-scoring sizes when satisfiable. Revision 5
                    // drops the steer: a smaller play is legal in the real game
                    // (it just scores 0, blind.lua:519-527), so the mask must
                    // allow it; the preview shows it as rejected (SP_REJECTED).
                    if !self.config.is_v5() {
                        if let Some(b) = g.blind.as_ref().and_then(|bl| bl.boss.as_ref()) {
                            if !b.disabled {
                                if let Some(n) = b.h_size_ge {
                                    if hand_n >= n {
                                        lo = lo.max(n as i32);
                                    }
                                }
                            }
                        }
                    }
                    m.select_bounds[0] = [lo.min(hi), hi];
                    if g.discards_left > 0 {
                        m.action_type[A_DISCARD] = true;
                        m.select_bounds[1] = [1i32.max(forced_n).min(hi), hi];
                    }
                    // Revision 5: bring a held card into the play window (the hand
                    // is longer than the window, and a reach is still allowed).
                    m.action_type[A_REACH] = self.config.is_v5()
                        && hand_n > HAND_WINDOW
                        && self.reach.len() < REACH_MAX;
                    // Build goals: only plays of the goal's hand type, or none (discard first).
                    if self.config.build.is_some() {
                        m.build = self.build_mask(&m);
                        if m.build.mode == crate::build::BM_NO_PLAY {
                            m.action_type[A_PLAY] = false;
                        }
                    }
                }
            }
            State::RoundEval => {
                m.action_type[A_CASH_OUT] = true;
            }
            State::Shop => {
                m.action_type[A_END_SHOP] = true;
                let shop = g.shop.as_ref().expect("shop state has a shop");
                for (i, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
                    m.shop_buy[i] = self.shop_card_buyable(c);
                    let is_cons = matches!(
                        center_set(&c.center_key).unwrap_or("Default"),
                        "Tarot" | "Planet" | "Spectral"
                    );
                    m.shop_buy_and_use[i] = is_cons
                        && self.can_afford(c.cost)
                        && self
                            .consumable_usable(&c.center_key, false)
                            .is_some_and(|(lo, _)| lo == 0);
                }
                let v5 = self.config.is_v5();
                if let Some(v) = &shop.voucher {
                    m.shop_buy[SHOP_VOUCHER_ROW] = voucher_buyable(g, v, v5);
                }
                for (e, v) in extra_voucher_rows(shop, self.voucher_cap()) {
                    let ok = voucher_buyable(g, v, v5);
                    if e < N_SHOP {
                        m.shop_buy[e] = ok;
                    } else {
                        m.shop_buy_x[e - N_SHOP] = ok;
                    }
                }
                for (i, p) in shop.boosters.iter().take(N_PACKS).enumerate() {
                    m.pack_open[i] = self.can_afford(p.cost);
                }
                m.action_type[A_BUY] = m.any_shop_buy();
                m.action_type[A_BUY_AND_USE] = m.shop_buy_and_use.iter().any(|&b| b);
                m.action_type[A_OPEN_PACK] = m.pack_open.iter().any(|&b| b);
                m.action_type[A_REROLL] =
                    g.reroll_cost == 0.0 || g.dollars - g.bankrupt_at >= g.reroll_cost;
            }
            State::PackOpen => {
                let pack = g.pack.as_ref().expect("pack state has a pack");
                for (i, item) in pack.cards.iter().take(MAX_PACK).enumerate() {
                    let key = &item.card.center_key;
                    m.pack_pick[i] = match center_set(key).unwrap_or("Default") {
                        "Tarot" | "Planet" | "Spectral" => {
                            self.consumable_usable(key, false).is_some()
                        }
                        "Joker" => {
                            let neg = item.card.edition == Some(GenEdition::Negative);
                            (g.jokers.len() as i64) < g.joker_slots + i64::from(neg)
                        }
                        _ => true,
                    };
                }
                m.action_type[A_PICK_PACK_CARD] = m.pack_pick.iter().any(|&b| b);
                // can_skip_booster (button_callbacks.lua:2131-2136): a Tarot / Spectral pack with an
                // empty dealt hand can be skipped only at a hand size of zero or less. The real game
                // soft-locks when that button is greyed AND no card left can be picked (a Mega pack
                // whose first pick, The Hanged Man / Immolate, destroyed the whole dealt hand and
                // whose other cards all need hand targets): the env keeps the skip then, so a
                // non-terminal state always has a legal action (the development log 29.24, Review).
                m.action_type[A_SKIP_PACK] = g.can_skip_pack() || !m.action_type[A_PICK_PACK_CARD];
            }
            State::GameOver => {}
        }
        m
    }

    pub fn has_legal_action(&self) -> bool {
        self.masks().action_type.iter().any(|&b| b)
    }

    // -----------------------------------------------------------------
    // Validation + step
    // -----------------------------------------------------------------

    fn check_subset(
        &self,
        pos: &[usize],
        bounds: [i32; 2],
        m: &Masks,
        what: &str,
    ) -> Result<(), String> {
        let n = pos.len() as i32;
        if n < bounds[0] || n > bounds[1] {
            return Err(format!(
                "{what}: selected {n} cards, bounds are [{}, {}]",
                bounds[0], bounds[1]
            ));
        }
        let mut seen = [false; MAX_HAND_R5];
        for &i in pos {
            if i >= self.hand_cap() || !m.card_at(i) {
                return Err(format!("{what}: card index {i} is not selectable"));
            }
            if seen[i] {
                return Err(format!("{what}: duplicate card index {i}"));
            }
            seen[i] = true;
        }
        for i in 0..self.hand_cap() {
            if m.card_forced_at(i) && !seen[i] {
                return Err(format!(
                    "{what}: forced card {i} (Cerulean Bell) must be included"
                ));
            }
        }
        Ok(())
    }

    pub fn validate(&self, a: &Action) -> Result<(), String> {
        if self.done {
            return Err("episode is done; call reset()".into());
        }
        let m = self.masks();
        self.validate_with(a, &m)
    }

    /// [`validate`](Self::validate) against caller-supplied masks. `m` MUST be
    /// `self.masks()` for the current state (the vec env keeps the masks it
    /// exported after the previous step/reset, so the pre-step masks are never
    /// rebuilt).
    pub fn validate_with(&self, a: &Action, m: &Masks) -> Result<(), String> {
        if self.done {
            return Err("episode is done; call reset()".into());
        }
        let t = a.type_index();
        if !m.action_type[t] {
            return Err(format!(
                "action type {t} is masked in state {:?}",
                self.game.state
            ));
        }
        match a {
            Action::Play(pos) => {
                self.check_subset(pos, m.select_bounds[0], m, "play")?;
                if m.build.mode == crate::build::BM_ONLY {
                    let z = HAND_TYPES[m.build.hand as usize];
                    if !self.play_is_type(pos, z) {
                        return Err(format!(
                            "play: the build goal allows only plays scored as {} (none face down, not rejected by the boss)",
                            z.name()
                        ));
                    }
                }
                Ok(())
            }
            Action::Discard(pos) => self.check_subset(pos, m.select_bounds[1], m, "discard"),
            Action::SellJoker(i) => {
                if *i >= self.joker_cap() || !m.joker_sell_at(*i) {
                    return Err(format!("sell_joker: slot {i} is masked"));
                }
                Ok(())
            }
            Action::SellConsumable(i) => {
                if *i >= self.cons_cap() || !m.consumable_sell_at(*i) {
                    return Err(format!("sell_consumable: slot {i} is masked"));
                }
                Ok(())
            }
            Action::UseConsumable(i, targets) => {
                if *i >= self.cons_cap() || !m.consumable_use_at(*i) {
                    return Err(format!("use_consumable: slot {i} is masked"));
                }
                let b = m.use_bounds_at(*i);
                let n = targets.len() as i32;
                if n < b[0] || n > b[1] {
                    return Err(format!(
                        "use_consumable: {n} targets, bounds are [{}, {}]",
                        b[0], b[1]
                    ));
                }
                let mut seen = [false; MAX_HAND_R5];
                for &tgt in targets {
                    if tgt >= self.hand_len() {
                        return Err(format!("use_consumable: target {tgt} out of range"));
                    }
                    if seen[tgt] {
                        return Err(format!("use_consumable: duplicate target {tgt}"));
                    }
                    seen[tgt] = true;
                }
                Ok(())
            }
            Action::MoveJoker(i, j) => {
                let n = self.game.jokers.len().min(self.joker_cap());
                if *i >= n || *j >= n || i == j {
                    return Err(format!("move_joker: invalid slots {i} -> {j}"));
                }
                Ok(())
            }
            Action::Buy(i) => {
                if *i >= N_SHOP + VOUCH_X5 || !m.shop_buy_at(*i) {
                    return Err(format!("buy: shop row {i} is masked"));
                }
                Ok(())
            }
            Action::BuyAndUse(i) => {
                if *i >= N_SHOP || !m.shop_buy_and_use[*i] {
                    return Err(format!("buy_and_use: shop row {i} is masked"));
                }
                Ok(())
            }
            Action::OpenPack(i) => {
                if *i >= N_PACKS || !m.pack_open[*i] {
                    return Err(format!("open_pack: booster row {i} is masked"));
                }
                Ok(())
            }
            Action::PickPackCard(i, targets) => {
                if *i >= MAX_PACK || !m.pack_pick[*i] {
                    return Err(format!("pick_pack_card: pack index {i} is masked"));
                }
                for &tgt in targets {
                    if tgt >= self.hand_len() {
                        return Err(format!("pick_pack_card: target {tgt} out of range"));
                    }
                }
                Ok(())
            }
            Action::Reach(p, s) => self.check_reach(*p, *s, m),
            _ => Ok(()), // covered by the type mask
        }
    }

    /// A reach swaps the card in window-space slot `p` (outside the window) with
    /// the one in window slot `s` (not a forced card: it must stay addressable).
    fn check_reach(&self, p: usize, s: usize, m: &Masks) -> Result<(), String> {
        let n = self.hand_len();
        if p < HAND_WINDOW || p >= n {
            return Err(format!("reach: slot {p} is not a held card outside the window"));
        }
        if s >= HAND_WINDOW {
            return Err(format!("reach: slot {s} is not inside the window"));
        }
        // The forced (Cerulean Bell) card of the arrangement must stay inside.
        let perm = self.hand_perm();
        if m.card_forced_at(perm.map(s)) {
            return Err(format!("reach: window slot {s} holds the forced card"));
        }
        Ok(())
    }

    /// Revision 5: Aura aimed at a FACE-DOWN card that already carries an
    /// edition. The real game lets the player click the hidden card but leaves
    /// the Use button inactive (card.lua:1545 reads the true edition), so
    /// nothing happens and the player learns the card has an edition. The env
    /// returns that no-op (no state change, a step is spent) instead of an
    /// engine rejection; the policy sees an unchanged observation.
    fn aura_blind_miss(&self, a: &Action) -> bool {
        if !self.config.is_v5() {
            return false;
        }
        let g = &self.game;
        let (is_aura, targets) = match a {
            Action::UseConsumable(i, t) => {
                (g.consumables.get(*i).is_some_and(|c| c.key == "c_aura"), t)
            }
            Action::PickPackCard(i, t) => (
                g.pack
                    .as_ref()
                    .and_then(|p| p.cards.get(*i))
                    .is_some_and(|it| it.card.center_key == "c_aura"),
                t,
            ),
            _ => return false,
        };
        is_aura
            && targets.len() == 1
            && g.hand
                .get(targets[0])
                .is_some_and(|c| c.face_down && c.edition.is_some())
    }

    fn apply(&mut self, a: &Action) -> Result<Option<LastPlay>, String> {
        // The reach arrangement lives until the next action that is not a reach.
        if let Action::Reach(p, s) = a {
            self.reach.push((*p as u8, *s as u8));
            return Ok(None);
        }
        self.reach.clear();
        if self.aura_blind_miss(a) {
            return Ok(None);
        }
        let g = &mut self.game;
        let ok = match a {
            Action::SelectBlind => {
                g.select_blind();
                true
            }
            Action::SkipBlind => {
                g.skip_blind();
                true
            }
            Action::Play(pos) => {
                if self.config.auto_card_order {
                    seat_best_card_order(g, pos);
                }
                let r = g.play(pos.clone());
                return Ok(Some(LastPlay {
                    hand_name: r.hand.name(),
                    chips: r.chips,
                    mult: r.mult,
                    score: r.score,
                    dollars: r.dollars,
                    debuffed: r.debuffed_hand,
                }));
            }
            Action::Discard(pos) => {
                g.discard(pos.clone());
                true
            }
            Action::SellJoker(i) => g.sell_joker(*i),
            Action::SellConsumable(i) => g.sell_consumable(*i),
            Action::UseConsumable(i, targets) => {
                if self.config.ordered_targets
                    && g.consumables.get(*i).is_some_and(|c| c.key == "c_death")
                {
                    seat_death_targets(g, targets);
                }
                g.use_consumable(*i, targets.clone())
            }
            // Single source of truth: Game::move_joker keeps jokers and
            // joker_meta in lockstep (validate() already bounds i, j and
            // guarantees i != j). The previous inline copy used a `> i` meta
            // guard that could desync the two vectors' ordering/length.
            // (a drop that the pinned sort of the joker area undoes is a legal, empty move)
            Action::MoveJoker(i, j) => {
                g.move_joker(*i, *j);
                true
            }
            Action::Reach(..) => true, // arrangement only (see `step_masked`)
            Action::Buy(i) => {
                if *i == SHOP_VOUCHER_ROW {
                    g.buy_voucher()
                } else if *i >= N_SHOP {
                    // Voucher-Tag voucher past the two old rows (revision 5 `x5` shop rows).
                    g.buy_voucher_at(1 + N_EXTRA_VOUCHER_ROWS + (*i - N_SHOP))
                } else if *i >= SHOP_EXTRA_VOUCHER_ROW0
                    && *i >= g.shop.as_ref().unwrap().jokers.len()
                {
                    // Voucher-Tag voucher shown in an unused card row.
                    g.buy_voucher_at(1 + (*i - SHOP_EXTRA_VOUCHER_ROW0))
                } else {
                    let key = g.shop.as_ref().unwrap().jokers[*i].center_key.clone();
                    match center_set(&key).unwrap_or("Default") {
                        "Joker" => g.buy_joker(*i),
                        "Tarot" | "Planet" | "Spectral" => g.buy_consumable(*i),
                        _ => g.buy_playing_card(*i),
                    }
                }
            }
            Action::BuyAndUse(i) => g.buy_and_use_consumable(*i),
            Action::Reroll => g.reroll(),
            Action::OpenPack(i) => g.buy_pack(*i),
            Action::PickPackCard(i, targets) => {
                if self.config.ordered_targets
                    && g.pack
                        .as_ref()
                        .and_then(|p| p.cards.get(*i))
                        .is_some_and(|it| it.card.center_key == "c_death")
                {
                    seat_death_targets(g, targets);
                }
                g.pack_pick(*i, targets.clone())
            }
            Action::SkipPack => {
                g.pack_skip();
                true
            }
            Action::CashOut => {
                g.cash_out();
                true
            }
            Action::EndShop => {
                g.end_shop();
                true
            }
            Action::RerollBoss => g.reroll_boss(),
        };
        if !ok {
            return Err(format!(
                "engine rejected action {a:?} (mask allowed it but the \
                 concrete arguments are invalid — e.g. Aura needs an \
                 edition-free target)"
            ));
        }
        Ok(None)
    }

    pub fn step(&mut self, a: &Action) -> Result<StepOut, String> {
        self.step_masked(a, None).map(|(out, _)| out)
    }

    /// One step that builds the post-step masks exactly ONCE.
    ///
    /// * `pre`: the masks of the current (pre-step) state if the caller already
    ///   has them (the masks it exported after the previous step/reset); `None`
    ///   rebuilds them. They MUST equal `self.masks()` -- any out-of-band
    ///   mutation of `game` invalidates them.
    /// * returns `(out, post)`: `post` is exactly what `self.masks()` returns
    ///   after this call (all-default once the episode is done), computed once
    ///   and shared by the stall guard and the exported mask.
    pub fn step_masked(
        &mut self,
        a: &Action,
        pre: Option<&Masks>,
    ) -> Result<(StepOut, Masks), String> {
        match pre {
            Some(m) => self.validate_with(a, m)?,
            None => self.validate(a)?,
        }
        // In-round tactician: replace the policy's play / discard (the policy's
        // own action was validated above, so a malformed submission still errors).
        let replaced: Option<Action> = if self.tac.is_some()
            && matches!(a, Action::Play(_) | Action::Discard(_))
        {
            match pre {
                Some(m) => self.tactician_override(a, m),
                None => {
                    let m = self.masks();
                    self.tactician_override(a, &m)
                }
            }
        } else {
            None
        };
        let a = replaced.as_ref().unwrap_or(a);
        let pre_state = self.game.state;
        let pre_won = self.game.won;
        let goal = self.goal_ante();
        let pre_ante = self.game.ante;
        let pre_blind_kind = self.game.blind.as_ref().map(|b| b.kind);
        let pre_blind_chips = self.game.blind.as_ref().map(|b| b.chips);
        let pre_dollars = self.game.dollars;
        // Deck-quality shaping is off by default: skip the (O(deck)) potential.
        let phi_on = self.config.reward.deck_quality_coef != 0.0;
        let pre_phi = if phi_on { deck_phi(&self.game) } else { 0.0 };
        // Revision 5: remember the hand cards about to be discarded face down.
        let blind_now: Vec<Card> = match a {
            Action::Discard(pos) if self.config.is_v5() => pos
                .iter()
                .filter_map(|&p| self.game.hand.get(p))
                .filter(|c| c.face_down)
                .copied()
                .collect(),
            _ => Vec::new(),
        };
        let last_play = self.apply(a)?;
        if self.config.is_v5() {
            self.blind_discards.extend(blind_now);
            if self.game.discard_pile.is_empty() {
                self.blind_discards.clear();
            }
        }
        if self.config.auto_order {
            self.auto_order_after(a);
        }
        self.steps += 1;
        // Consecutive move_joker counter (move budget): any other action resets.
        self.joker_moves = if matches!(a, Action::MoveJoker(..)) {
            self.joker_moves.saturating_add(1)
        } else {
            0
        };

        let mut out = StepOut {
            last_play,
            ..Default::default()
        };
        // Build goals: count the play, then a first arrival at an ante's Blind Select (a switch).
        self.build_after_step(out.last_play.as_ref());
        let g = &self.game;
        let r = &self.config.reward;

        // Hand-type push (`reward_type_play`): once per play, by the type the engine scored. A play the
        // boss rejected (The Mouth / The Eye / The Psychic: `debuffed`) scored nothing and pays nothing.
        if let (Some(tp), Some(lp)) = (&r.type_play, &out.last_play) {
            if !lp.debuffed {
                if let Some(t) = HAND_TYPES.iter().position(|h| h.name() == lp.hand_name) {
                    if tp[t] != 0.0 {
                        out.reward += tp[t];
                    }
                }
            }
        }

        // Blind cleared: any transition into RoundEval (plays, and sells
        // that disable Verdant Leaf mid-round).
        if g.state == State::RoundEval && pre_state != State::RoundEval {
            out.blind_cleared = true;
            let f = pre_ante as f64 / goal.max(1) as f64;
            out.reward += r.blind_base * f;
            if pre_blind_kind == Some(BlindKind::Boss) {
                out.reward += r.boss_extra * f;
                // Depth after the win: a boss at a new deepest ante above the goal, once per ante.
                if r.post_goal_ante != 0.0 && self.goal_reached && pre_ante > goal && pre_ante > self.post_goal_paid {
                    out.reward += r.post_goal_ante;
                    self.post_goal_paid = pre_ante;
                }
            }
            // Score shaping: reward the chips actually scored this round.
            // `g.chips` still holds the round total here -- it is only reset
            // to 0 when the next blind is set / at cash_out (game.rs:648,1882).
            // ln1p_sat: finite for inf / NaN chips (0 * ln(1 + inf) was NaN).
            out.reward += r.score_coef * ln1p_sat(g.chips);
            // Strength tie-breaker: decades of overkill on the blind just cleared. The
            // requirement is read after the step (a boss disabled mid-round has its final
            // requirement there); the pre-step value covers a blind already taken away.
            if r.margin_coef != 0.0 {
                let req = g.blind.as_ref().map(|b| b.chips).or(pre_blind_chips).unwrap_or(f64::NAN);
                out.reward += r.margin_coef * clear_margin(g.chips, req, r.margin_decades);
            }
        }
        // Gold-farming shaping: dollars gained this step (realized at cash_out
        // and from in-round money jokers). Summed over a round this is the net
        // money gained. money_coef defaults to 0.0 (no effect).
        let d_dollars = g.dollars - pre_dollars;
        out.reward += r.money_coef * if d_dollars.is_finite() { d_dollars } else { 0.0 };
        // Living cost: every step costs step_penalty, so no-op stall loops
        // (e.g. spamming move-joker to dodge a risky play) are punished and the
        // agent is pushed to make progress. Default 0.0 (no effect).
        out.reward -= r.step_penalty;
        // Deck-quality potential shaping: phi(deck') - phi(deck). Potential-based,
        // so the optimal policy is unchanged. deck_quality_coef defaults to 0.0
        // (byte-identical reward, so the potential is not even computed).
        if phi_on {
            out.reward += r.deck_quality_coef * (deck_phi(g) - pre_phi);
        }
        // Goal reached: the boss of ante `goal` has fallen (ante > goal). At the
        // game's own horizon this is exactly the first win (`Game::won`, set by
        // the engine when ante > win_ante), so a run without a goal key is
        // unchanged; at any other goal it is the ante crossing itself.
        let goal_hit = if goal == g.win_ante {
            g.won && !pre_won
        } else {
            pre_ante <= goal && g.ante > goal
        };
        // Once per episode: in an endless run Hieroglyph / Petroglyph lower the
        // ante (engine game.rs `apply_voucher`), so the ante can cross the goal
        // upward again; every crossing after the first pays nothing.
        if goal_hit && !self.goal_reached {
            self.goal_reached = true;
            out.reward += r.win_bonus;
            if !self.config.endless {
                out.terminated = true;
            }
        }
        // Loss: log-fraction of the blind requirement.
        if g.state == State::GameOver {
            out.terminated = true;
            if let Some(bl) = &g.blind {
                // An unclearable round (a NaN requirement from ante 39, or an
                // inf one: ln1p_sat saturates both to the same ceiling) must not
                // read as "nearly cleared" when the score is inf too (inf / inf
                // saturated to 1.0): no loss credit. Finite requirements keep the
                // plain log fraction, bit for bit.
                if bl.chips > 0.0 && bl.chips.is_finite() {
                    let frac = ln1p_sat(g.chips) / ln1p_sat(bl.chips);
                    out.reward += r.loss_frac_scale * frac.clamp(0.0, 1.0);
                }
            }
        }
        if !out.terminated && self.steps >= self.config.max_steps {
            out.truncated = true;
        }
        // Post-step masks, built once. `self.done` is still false here, so
        // `masks()` is the real mask; the stall guard (theoretical: empty hand,
        // no discards, nothing else legal) truncates rather than deadlocks.
        let mut post = Masks::default();
        if !out.terminated && !out.truncated {
            post = self.masks();
            if !post.action_type.iter().any(|&b| b) {
                out.truncated = true;
            }
        }
        self.done = out.terminated || out.truncated;
        if self.done {
            // `masks()` of a finished episode is all-default.
            post = Masks::default();
        }
        Ok((out, post))
    }

    // -----------------------------------------------------------------
    // Legal-action enumeration (search / debug / random-legal agents)
    // -----------------------------------------------------------------

    pub fn legal_actions(&self) -> Vec<Action> {
        self.legal_actions_upto(usize::MAX)
    }

    /// The first `cap` entries of [`legal_actions`](Self::legal_actions), in
    /// the same order, without enumerating (and allocating) the rest -- the
    /// fallback rule ("execute the first legal action") needs only `cap = 1`.
    pub fn legal_actions_upto(&self, cap: usize) -> Vec<Action> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        let m = self.masks();
        let g = &self.game;
        macro_rules! full {
            () => {
                if out.len() >= cap {
                    out.truncate(cap);
                    return out;
                }
            };
        }
        if m.action_type[A_SELECT_BLIND] {
            out.push(Action::SelectBlind);
        }
        if m.action_type[A_SKIP_BLIND] {
            out.push(Action::SkipBlind);
        }
        full!();
        // Plays and discards are enumerated over the first MAX_HAND cards (plus a forced
        // card anywhere): the full set of a 32-card hand is ~240k actions. The masks and
        // the validator accept any card; the policy reaches the others with `Reach`.
        let hand_cap = self.hand_cap();
        let selectable: Vec<usize> = (0..hand_cap)
            .filter(|&i| m.card_at(i) && (i < MAX_HAND || m.card_forced_at(i)))
            .collect();
        let forced: Vec<usize> = (0..hand_cap).filter(|&i| m.card_forced_at(i)).collect();
        if m.action_type[A_PLAY] {
            if m.build.mode == crate::build::BM_ONLY {
                // Build goal: exactly the window subsets the mask allows (real positions).
                let perm = self.hand_perm();
                for (r, s) in balatro_engine::preview::SUBSETS.iter().enumerate() {
                    if m.build.allows(r) {
                        out.push(Action::Play(perm.real_sorted(&s.to_vec())));
                    }
                }
            } else {
                push_subsets(&mut out, &selectable, &forced, m.select_bounds[0], true, cap);
            }
        }
        full!();
        if m.action_type[A_DISCARD] {
            push_subsets(&mut out, &selectable, &forced, m.select_bounds[1], false, cap);
        }
        full!();
        for i in 0..self.joker_cap() {
            if m.joker_sell_at(i) {
                out.push(Action::SellJoker(i));
            }
        }
        full!();
        for i in 0..self.cons_cap() {
            if m.consumable_sell_at(i) {
                out.push(Action::SellConsumable(i));
            }
        }
        full!();
        for i in 0..self.cons_cap() {
            if !m.consumable_use_at(i) {
                continue;
            }
            let key = g.consumables[i].key.clone();
            for targets in self.target_sets(&key, m.use_bounds_at(i)) {
                out.push(Action::UseConsumable(i, targets));
            }
            full!();
        }
        if m.action_type[A_MOVE_JOKER] {
            let n = g.jokers.len().min(self.joker_cap());
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        out.push(Action::MoveJoker(i, j));
                    }
                }
            }
        }
        full!();
        for i in 0..N_SHOP {
            if m.shop_buy[i] {
                out.push(Action::Buy(i));
            }
            if m.shop_buy_and_use[i] {
                out.push(Action::BuyAndUse(i));
            }
            full!();
        }
        for r in 0..VOUCH_X5 {
            if m.shop_buy_x[r] {
                out.push(Action::Buy(N_SHOP + r));
            }
        }
        full!();
        if m.action_type[A_REROLL] {
            out.push(Action::Reroll);
        }
        full!();
        for i in 0..N_PACKS {
            if m.pack_open[i] {
                out.push(Action::OpenPack(i));
            }
        }
        full!();
        if m.action_type[A_PICK_PACK_CARD] {
            let pack = g.pack.as_ref().unwrap();
            for (i, item) in pack.cards.iter().take(MAX_PACK).enumerate() {
                if !m.pack_pick[i] {
                    continue;
                }
                let key = &item.card.center_key;
                if matches!(
                    center_set(key).unwrap_or("Default"),
                    "Tarot" | "Planet" | "Spectral"
                ) {
                    if let Some(bounds) = self.consumable_usable(key, false) {
                        for targets in
                            self.target_sets(key, [bounds.0 as i32, bounds.1 as i32])
                        {
                            out.push(Action::PickPackCard(i, targets));
                        }
                    }
                } else {
                    out.push(Action::PickPackCard(i, Vec::new()));
                }
                full!();
            }
        }
        if m.action_type[A_SKIP_PACK] {
            out.push(Action::SkipPack);
        }
        full!();
        if m.action_type[A_CASH_OUT] {
            out.push(Action::CashOut);
        }
        full!();
        if m.action_type[A_END_SHOP] {
            out.push(Action::EndShop);
        }
        if m.action_type[A_REROLL_BOSS] {
            out.push(Action::RerollBoss);
        }
        // Reach actions (window-space slot pairs, revision 5): they change nothing in the
        // game, so they come last (the first-legal fallback never lands on one).
        if m.action_type[A_REACH] {
            for p in HAND_WINDOW..self.hand_len() {
                for s in 0..HAND_WINDOW {
                    if self.check_reach(p, s, &m).is_ok() {
                        out.push(Action::Reach(p, s));
                    }
                }
            }
        }
        out
    }

    /// Concrete VALID target sets for a consumable (engine-accepted).
    fn target_sets(&self, key: &str, bounds: [i32; 2]) -> Vec<Vec<usize>> {
        let hand_n = self.hand_len();
        if bounds == [0, 0] {
            return vec![Vec::new()];
        }
        let mut sets = Vec::new();
        if key == "c_aura" {
            // The engine-accepted targets: every editionless card (a face-down
            // one included from revision 5, where it is a legal click).
            for i in 0..hand_n {
                if self.game.hand[i].edition.is_none() {
                    sets.push(vec![i]);
                }
            }
            return sets;
        }
        if key == "c_death" {
            // Click order matters (left card becomes the right card).
            for a in 0..hand_n {
                for b in 0..hand_n {
                    if a != b {
                        sets.push(vec![a, b]);
                    }
                }
            }
            return sets;
        }
        let idx: Vec<usize> = (0..hand_n).collect();
        for k in bounds[0].max(1) as usize..=bounds[1] as usize {
            combos(&idx, k, &mut |c| sets.push(c.to_vec()));
        }
        sets
    }

    // -----------------------------------------------------------------
    // Observation
    // -----------------------------------------------------------------

    pub fn obs(&self) -> Obs {
        let mut o = Obs {
            hand: vec![0.0; MAX_HAND * F_CARD],
            jokers_id: vec![0; MAX_JOKERS],
            jokers: vec![0.0; MAX_JOKERS * F_JOKER],
            consumables_id: vec![0; MAX_CONS],
            consumables: vec![0.0; MAX_CONS * F_CONS],
            shop_id: vec![0; N_SHOP],
            shop: vec![0.0; N_SHOP * F_SHOP],
            pack_id: vec![0; MAX_PACK],
            pack: vec![0.0; MAX_PACK * F_CARD],
            pack_effect: vec![0.0; MAX_PACK * F_CE],
            deck_remaining: vec![0.0; DECK_REMAINING],
            deck_aux: vec![0.0; DECK_AUX],
            deck_mods: vec![0.0; MAX_DECK_MODS * F_CARD],
            global: vec![0.0; GLOBAL_LEN],
            global_ids: vec![0; GLOBAL_IDS_LEN],
            sub_play: vec![0.0; N_SUB * F_SUB_PLAY],
            g_pv: vec![0.0; G_PV_LEN],
            shop_x: vec![0.0; N_SHOP * F_SHOP_X],
            pack_x: vec![0.0; MAX_PACK * F_SHOP_X],
            jokers_x: vec![0.0; MAX_JOKERS * F_JOKER_X],
            g_x: vec![0.0; G_X_LEN],
            g_r5: vec![0.0; G_R5_LEN],
            tok_r5: vec![0.0; R5T_ROWS * F_CARD],
            x5: vec![0.0; X5_LEN],
            x5_id: vec![0; X5_ID_LEN],
            g_build: vec![0.0; G_BUILD_LEN],
        };
        {
            let mut m = ObsMut {
                hand: &mut o.hand,
                jokers_id: &mut o.jokers_id,
                jokers: &mut o.jokers,
                consumables_id: &mut o.consumables_id,
                consumables: &mut o.consumables,
                shop_id: &mut o.shop_id,
                shop: &mut o.shop,
                pack_id: &mut o.pack_id,
                pack: &mut o.pack,
                pack_effect: &mut o.pack_effect,
                deck_remaining: &mut o.deck_remaining,
                deck_aux: &mut o.deck_aux,
                deck_mods: &mut o.deck_mods,
                global: &mut o.global,
                global_ids: &mut o.global_ids,
                sub_play: &mut o.sub_play,
                g_pv: &mut o.g_pv,
                shop_x: &mut o.shop_x,
                pack_x: &mut o.pack_x,
                jokers_x: &mut o.jokers_x,
                g_x: &mut o.g_x,
                g_r5: &mut o.g_r5,
                tok_r5: &mut o.tok_r5,
                x5: &mut o.x5,
                x5_id: &mut o.x5_id,
                g_build: &mut o.g_build,
            };
            self.fill_obs(&mut m);
        }
        o
    }

    /// Write the observation straight into one packed row (`f`: `OBS_F` f32,
    /// `ids`: `OBS_I` i64; layout in [`crate::packed`]). Zeroes the row first.
    /// Shares [`fill_obs`](Self::fill_obs) with [`obs`](Self::obs), so the two
    /// can never drift.
    pub fn obs_into(&self, f: &mut [f32], ids: &mut [i64]) {
        use crate::packed::{OBS_F, OBS_F_FIELDS as FF, OBS_I, OBS_I_FIELDS as IF};
        assert_eq!(f.len(), OBS_F, "obs_into: f32 row length");
        assert_eq!(ids.len(), OBS_I, "obs_into: i64 row length");
        f.fill(0.0);
        ids.fill(0);
        fn take<'a, T>(s: &mut &'a mut [T], n: usize) -> &'a mut [T] {
            let (a, b) = std::mem::take(s).split_at_mut(n);
            *s = b;
            a
        }
        let mut f = f;
        let mut ids = ids;
        let hand = take(&mut f, FF[0].len);
        let jokers = take(&mut f, FF[1].len);
        let consumables = take(&mut f, FF[2].len);
        let shop = take(&mut f, FF[3].len);
        let pack = take(&mut f, FF[4].len);
        let pack_effect = take(&mut f, FF[5].len);
        let deck_remaining = take(&mut f, FF[6].len);
        let deck_aux = take(&mut f, FF[7].len);
        let deck_mods = take(&mut f, FF[8].len);
        let global = take(&mut f, FF[9].len);
        let sub_play = take(&mut f, FF[10].len);
        let g_pv = take(&mut f, FF[11].len);
        let shop_x = take(&mut f, FF[12].len);
        let pack_x = take(&mut f, FF[13].len);
        let jokers_x = take(&mut f, FF[14].len);
        let g_x = take(&mut f, FF[15].len);
        let g_r5 = take(&mut f, FF[16].len);
        let tok_r5 = take(&mut f, FF[17].len);
        let x5 = take(&mut f, FF[18].len);
        let g_build = take(&mut f, FF[19].len);
        let jokers_id = take(&mut ids, IF[0].len);
        let consumables_id = take(&mut ids, IF[1].len);
        let shop_id = take(&mut ids, IF[2].len);
        let pack_id = take(&mut ids, IF[3].len);
        let global_ids = take(&mut ids, IF[4].len);
        let x5_id = take(&mut ids, IF[5].len);
        let mut m = ObsMut {
            hand,
            jokers_id,
            jokers,
            consumables_id,
            consumables,
            shop_id,
            shop,
            pack_id,
            pack,
            pack_effect,
            deck_remaining,
            deck_aux,
            deck_mods,
            global,
            global_ids,
            sub_play,
            g_pv,
            shop_x,
            pack_x,
            jokers_x,
            g_x,
            g_r5,
            tok_r5,
            x5,
            x5_id,
            g_build,
        };
        self.fill_obs(&mut m);
    }

    /// The single observation builder. Every slice of `o` must be zeroed.
    pub fn fill_obs(&self, o: &mut ObsMut<'_>) {
        let g = &self.game;
        let cat = catalog();
        // ---- build goal (zero without the key or with the goal none) ----
        if self.config.build.is_some() && self.bs.cur != 0 {
            o.g_build[self.bs.cur as usize - 1] = 1.0;
        }

        // ---- hand ----
        let perm = self.hand_perm();
        for k in 0..g.hand.len().min(self.hand_cap()) {
            let row = if k < MAX_HAND {
                &mut o.hand[k * F_CARD..(k + 1) * F_CARD]
            } else {
                let r = X5_HAND + (k - MAX_HAND) * F_CARD;
                &mut o.x5[r..r + F_CARD]
            };
            fill_card_row(row, &g.hand[perm.map(k)]);
        }

        // ---- jokers ----
        for i in 0..g.jokers.len().min(self.joker_cap()) {
            let j = &g.jokers[i];
            let key: &str = g
                .joker_meta
                .get(i)
                .map(|meta| meta.key.as_str())
                .unwrap_or_else(|| j.kind.key());
            let row = if i < MAX_JOKERS {
                o.jokers_id[i] = cat.id(key);
                &mut o.jokers[i * F_JOKER..(i + 1) * F_JOKER]
            } else {
                o.x5_id[X5I_JOKERS + i - MAX_JOKERS] = cat.id(key);
                let r = X5_JOKERS + (i - MAX_JOKERS) * F_JOKER;
                &mut o.x5[r..r + F_JOKER]
            };
            row[J_PRESENT] = 1.0;
            row[J_RARITY] = catalog::rarity(key) as f32;
            row[J_SELL] = l2(g.joker_sell_value(i));
            row[J_ED] = card_edition_id(j.edition) as f32;
            row[J_ETERNAL] = j.eternal as u8 as f32;
            row[J_PERISH] = j.perishable as u8 as f32;
            row[J_RENTAL] = j.rental as u8 as f32;
            row[J_DEBUFF] = j.debuff as u8 as f32;
            row[J_MULT] = l2(j.mult);
            row[J_TMULT] = l2(j.t_mult);
            row[J_TCHIPS] = l2(j.t_chips);
            row[J_XMULT] = l2(j.x_mult);
            row[J_CHIPS] = l2(j.chips);
            row[J_EXTRA] = l2(j.extra);
            row[J_POS] = i as f32 / MAX_JOKERS as f32;
            row[J_PERISH_TALLY] = j.perish_tally as f32 / PERISHABLE_ROUNDS as f32;
        }

        // ---- consumables ----
        for i in 0..g.consumables.len().min(self.cons_cap()) {
            let c = &g.consumables[i];
            let row = if i < MAX_CONS {
                o.consumables_id[i] = cat.id(&c.key);
                &mut o.consumables[i * F_CONS..(i + 1) * F_CONS]
            } else {
                o.x5_id[X5I_CONS + i - MAX_CONS] = cat.id(&c.key);
                let r = X5_CONS + (i - MAX_CONS) * F_CONS;
                &mut o.x5[r..r + F_CONS]
            };
            row[CO_PRESENT] = 1.0;
            row[CO_NEG] = c.negative as u8 as f32;
            row[CO_SELL] = l2(g.consumable_sell_value(i));
            fill_consumable_effect(&mut row[CO_EFFECT..CO_EFFECT + F_CE], &c.key);
        }

        // ---- shop ----
        if let Some(shop) = &g.shop {
            for (i, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
                fill_shop_row(&mut o.shop, &mut o.shop_id, i, c, shop_kind(&c.center_key));
            }
            if let Some(v) = &shop.voucher {
                fill_shop_row(
                    &mut o.shop,
                    &mut o.shop_id,
                    SHOP_VOUCHER_ROW,
                    v,
                    SHOP_KIND_VOUCHER,
                );
            }
            for (row, v) in extra_voucher_rows(shop, self.voucher_cap()) {
                #[cfg(feature = "pick_trace")]
                balatro_engine::pick_trace::note("EXTRA_VOUCHER_ROW", true, &[]);
                if row < N_SHOP {
                    fill_shop_row(&mut o.shop, &mut o.shop_id, row, v, SHOP_KIND_VOUCHER);
                } else {
                    let r = row - N_SHOP;
                    fill_shop_row(
                        &mut o.x5[X5_SHOP..X5_SHOP + VOUCH_X5 * F_SHOP],
                        &mut o.x5_id[X5I_SHOP..X5I_SHOP + VOUCH_X5],
                        r,
                        v,
                        SHOP_KIND_VOUCHER,
                    );
                }
            }
            for (i, p) in shop.boosters.iter().take(N_PACKS).enumerate() {
                fill_shop_row(
                    &mut o.shop,
                    &mut o.shop_id,
                    SHOP_PACK_ROW0 + i,
                    p,
                    SHOP_KIND_PACK,
                );
            }
        }

        // ---- open pack ----
        if let Some(pack) = &g.pack {
            for (i, item) in pack.cards.iter().take(MAX_PACK).enumerate() {
                o.pack_id[i] = cat.id(&item.card.center_key);
                // Consumable-effect block for consumable-pack cards (obs-v3):
                // lets the agent see "destroy 2" vs "+2 planet levels" BEFORE
                // picking. Zero for Standard (playing card) / Buffoon (joker).
                if matches!(
                    center_set(&item.card.center_key).unwrap_or("Default"),
                    "Tarot" | "Planet" | "Spectral"
                ) {
                    fill_consumable_effect(
                        &mut o.pack_effect[i * F_CE..(i + 1) * F_CE],
                        &item.card.center_key,
                    );
                }
                let row = &mut o.pack[i * F_CARD..(i + 1) * F_CARD];
                row[C_PRESENT] = 1.0;
                row[C_ED] = gen_edition_id(item.card.edition) as f32;
                row[C_SEAL] = seal_id(item.seal) as f32;
                if let Some(front) = &item.card.front_key {
                    let b = front.as_bytes();
                    let rank = balatro_engine::deck::rank_from_letter(b[2] as char);
                    let suit = balatro_engine::deck::suit_from_letter(b[0] as char);
                    row[C_RANK + (rank - 2) as usize] = 1.0;
                    row[C_SUIT + suit_index(suit)] = 1.0;
                    row[C_ENH] = enhancement_id_from_center(&item.card.center_key) as f32;
                }
            }
        }

        // ---- deck remaining ----
        // The reported draw-pile distribution folds in FACE-DOWN hand cards
        // (fairness / info-leak fix): the agent knows its full deck
        // composition, visible hand and discard, so by conservation it could
        // EXACTLY deduce the identities dealt face-down (defeating The
        // Fish/House/Mark/Wheel) — something a human cannot do. Pooling each
        // face-down card back into deck_remaining (and the enhancement / seal
        // / edition aux counts) makes a face-down slot indistinguishable from
        // a still-in-deck card: "N cards are face-down, each drawn from this
        // pooled distribution", matching human uncertainty. The face_down FLAG
        // and slot position stay (see `fill_card_row`); only the identity
        // becomes non-deducible. Zone sizes (deck_aux[0..3]) stay the TRUE
        // draw-pile / hand / discard counts — the agent already sees how many
        // slots are face-down, so keeping them exact leaks nothing.
        for c in &g.deck.cards {
            fold_card_distribution(&mut o.deck_remaining, &mut o.deck_aux, c);
        }
        // v4: fold EVERY face-down hand card (hands above MAX_HAND exist, e.g.
        // 23 cards under a hand-size stack); v3 only folded the first MAX_HAND,
        // which left a face-down card beyond slot 16 distinguishable from the
        // pooled distribution (found by the determinize-invariance test).
        let fold_n = if self.config.is_v4() { usize::MAX } else { MAX_HAND };
        for c in g.hand.iter().take(fold_n).filter(|c| c.face_down) {
            fold_card_distribution(&mut o.deck_remaining, &mut o.deck_aux, c);
        }
        o.deck_aux[0] = g.deck.cards.len() as f32;
        o.deck_aux[1] = g.hand.len() as f32;
        o.deck_aux[2] = g.discard_pile.len() as f32;

        // ---- deck modified-card tokens (obs v2 H1) ----
        // The JOINT identity (rank <-> enhancement/seal/edition) of every
        // MODIFIED card in the SAME unseen pool the fold uses (draw pile +
        // face-down hand), which a human deck-view shows but the marginal
        // histograms above hide. Canonically sorted so no draw order leaks;
        // capped at MAX_DECK_MODS. Plain cards stay in deck_remaining. Same pool
        // as the fold keeps joint tokens and deck_aux marginals consistent (no
        // subtraction leak about which face-down slots are modified).
        let v5 = self.config.is_v5();
        let mut mods: Vec<&Card> = g
            .deck
            .cards
            .iter()
            .chain(g.hand.iter().take(fold_n).filter(|c| c.face_down))
            .filter(|c| is_modified(c) || (v5 && c.perma_bonus > 0.0))
            .collect();
        if v5 {
            // Revision 5 shows the board columns too (Hiker's chips, a debuff, The Pillar's mark):
            // they break the ties of the base key, so two cards that differ only there are never
            // listed in draw order (found by the wall-start resample test, docs/BUILD_GOALS.md).
            mods.sort_by(|a, b| {
                deck_mod_sort_key(a).cmp(&deck_mod_sort_key(b)).then_with(|| deck_mod_board_key(a).cmp(&deck_mod_board_key(b)))
            });
        } else {
            mods.sort_by_key(|c| deck_mod_sort_key(c));
        }
        for (i, c) in mods.iter().take(MAX_DECK_MODS).enumerate() {
            let row = &mut o.deck_mods[i * F_CARD..(i + 1) * F_CARD];
            fill_deck_mod_row(row, c);
            if v5 {
                fill_deck_mod_board_cols(row, c);
            }
        }
        if v5 {
            // The list past MAX_DECK_MODS continues in `tok_r5`.
            for (i, c) in mods.iter().skip(MAX_DECK_MODS).take(MAX_DECK_MODS_X).enumerate() {
                let r = (R5T_DECK_X0 + i) * F_CARD;
                let row = &mut o.tok_r5[r..r + F_CARD];
                fill_deck_mod_row(row, c);
                fill_deck_mod_board_cols(row, c);
            }
            let total = mods.len();
            let over = total.saturating_sub(MAX_DECK_MODS + MAX_DECK_MODS_X);
            o.g_r5[R5_DECK_MODS_TOTAL] = ((1.0 + total as f32).log2() / 8.0) as f32;
            o.g_r5[R5_DECK_MODS_OVERFLOW] = (over as f32 / 16.0).min(1.0);
        }

        // ---- global ----
        let gl = &mut o.global;
        gl[G_STATE + state_index(g.state)] = 1.0;
        gl[G_BLIND_ON_DECK + self.blind_on_deck() as usize] = 1.0;
        if let Some(bl) = &g.blind {
            gl[G_HAS_BLIND] = 1.0;
            gl[G_BLIND_KIND + bl.kind as usize] = 1.0;
            gl[G_BLIND_CHIPS] = l2_req(bl.chips);
            gl[G_BLIND_DOLLARS] = bl.dollars as f32;
            gl[G_CHIPS_RATIO] = if bl.chips.is_nan() {
                // NaN requirement (ante >= 39): never clearable, no progress.
                0.0
            } else if bl.chips > 0.0 && bl.chips.is_finite() {
                // NaN (inf / inf, NaN round chips) reads as no progress.
                let r = (g.chips / bl.chips) as f32;
                if r.is_nan() { 0.0 } else { r.clamp(0.0, 2.0) }
            } else {
                2.0
            };
        }
        gl[G_CHIPS] = l2(g.chips);
        let goal = self.goal_ante();
        gl[G_ANTE] = g.ante as f32 / goal.max(1) as f32;
        gl[G_ANTE_LOG] = l2(g.ante as f64);
        gl[G_ROUND] = l2(g.round as f64);
        gl[G_WIN_ANTE] = goal as f32 / 8.0;
        gl[G_DOLLARS] = l2(g.dollars);
        gl[G_BANKRUPT_AT] = l2(g.bankrupt_at);
        // A challenge's `no_interest` rule pays nothing, so the interest columns read 0 there (the
        // Green deck's own `no_interest` keeps showing them: its observations are frozen by the
        // golden digests).
        if !(g.challenge.is_some() && g.no_interest) {
            gl[G_INTEREST_AMOUNT] = g.interest_amount as f32;
            gl[G_INTEREST_CAP] = (g.interest_cap.clamp(0.0, 1.0e6) / 25.0) as f32;
            gl[G_INTEREST_BRACKET] =
                ((g.dollars.max(0.0).min(g.interest_cap) / 5.0).floor() / 5.0) as f32;
        }
        gl[G_HANDS_LEFT] = g.hands_left as f32;
        gl[G_DISCARDS_LEFT] = g.discards_left as f32;
        // The dealt hand size, `G.hand.config.card_limit` = max(0, hand size): what the UI shows and
        // what the game deals. A hand size of zero or below is encoded as 0.0 (the stored signed value
        // is not shown: the jokers that cause it are in the observation, and below zero the game
        // behaves exactly as at zero until the debt is paid). Finite and >= 0 in every state; the
        // old `usize` value wrapped to ~1e19 here (the 1.15e18 column of the night-1 guard rows).
        gl[G_HAND_SIZE] = g.hand_limit() as f32 / MAX_HAND as f32;
        gl[G_HAND_COUNT] = g.hand.len() as f32 / MAX_HAND as f32;
        gl[G_JOKER_SLOTS] = g.joker_slots as f32 / MAX_JOKERS as f32;
        gl[G_JOKER_COUNT] = g.jokers.len() as f32 / MAX_JOKERS as f32;
        gl[G_JOKER_FREE] =
            (g.joker_slots - g.jokers.len() as i64).max(0) as f32 / MAX_JOKERS as f32;
        gl[G_CONS_SLOTS] = g.consumable_slots as f32 / MAX_CONS as f32;
        gl[G_CONS_COUNT] = g.consumables.len() as f32 / MAX_CONS as f32;
        gl[G_DECK_LEN] = g.deck.cards.len() as f32 / 52.0;
        gl[G_DISCARD_LEN] = g.discard_pile.len() as f32 / 52.0;
        gl[G_REROLL_COST] = l2(g.reroll_cost);
        gl[G_FREE_REROLLS] = g.free_rerolls as f32;
        for (i, s) in g.blind_states.iter().enumerate() {
            gl[G_BLIND_STATES + i * 6 + blind_state_index(*s)] = 1.0;
        }
        for (i, &h) in HAND_TYPES.iter().enumerate() {
            let hl = g.levels.get(h);
            let base = G_HAND_LEVELS + i * G_HAND_LEVELS_STRIDE;
            gl[base] = l2(hl.level as f64);
            gl[base + 1] = l2(hl.chips);
            gl[base + 2] = l2(hl.mult);
            gl[base + 3] = l2(hl.played as f64);
            gl[base + 4] = l2(hl.played_this_round as f64); // obs v2 F2: l2-scale
            gl[base + 5] = hl.visible as u8 as f32;
        }
        for key in &g.item_ctx.used_vouchers {
            if let Some(i) = catalog::voucher_index(key) {
                gl[G_VOUCHERS + i] = 1.0;
            }
        }
        for t in &g.tags {
            if let Some(i) = catalog::tag_index(&t.key) {
                gl[G_TAGS + i] += 1.0;
            }
        }
        // v4 leak closure (ii): the next ante's skip tags are redrawn at cash_out
        // (game.rs) but only shown on the next blind-select screen. Revision 5
        // shows them: the real game's Run Info > Blinds tab displays them in the
        // post-boss shop (see `next_ante_hidden`).
        if !self.next_ante_hidden_in_obs() {
            if let Some(i) = catalog::tag_index(&g.tag_small) {
                gl[G_TAG_SMALL + i] = 1.0;
            }
            if let Some(i) = catalog::tag_index(&g.tag_big) {
                gl[G_TAG_BIG + i] = 1.0;
            }
        }
        if let Some(pack) = &g.pack {
            gl[G_PACK_KIND + pack_kind_index(pack.kind)] = 1.0;
            gl[G_PACK_CHOICES] = pack.choices_left as f32 / 2.0;
            gl[G_PACK_COUNT] = pack.cards.len() as f32 / MAX_PACK as f32;
            o.global_ids[GID_PACK] = cat.id(&pack.key);
        }
        gl[G_MOST_PLAYED + hand_type_index(g.most_played)] = 1.0;
        if let Some(h) = g.last_hand_played {
            gl[G_LAST_HAND + hand_type_index(h)] = 1.0;
        }
        gl[G_HANDS_PLAYED_TOTAL] = l2(g.hands_played_total as f64);
        gl[G_SKIPS] = g.skips as f32;
        gl[G_UNUSED_DISCARDS] = l2(g.unused_discards as f64);
        gl[G_ROUND_EVAL_DOLLARS] = l2(g.round_eval_dollars);
        gl[G_PROB_NORMAL] = g.prob_normal as f32;
        gl[G_TAROT_USED] = l2(g.tarot_used_total as f64);
        gl[G_PLANETS_USED] = g.planets_used.len() as f32 / 12.0;
        gl[G_ECTO_MINUS] = g.ecto_minus as f32;
        gl[G_TEMP_HANDSIZE] = g.temp_handsize as f32;
        gl[G_ANTE_SCALING] = g.ante_scaling as f32;
        gl[G_STAKE] = g.stake as f32 / 8.0;

        // Boss features: the current blind's live boss state when active,
        // otherwise the upcoming boss key's static effect class.
        // L1 fairness: after a boss defeat, cash_out reassigns g.boss to the
        // NEXT ante's boss AND resets blind_states to all-Upcoming
        // (game.rs:1879-1893). During that post-boss shop the next ante's boss
        // must stay hidden (the real game shows "?"), so only fall back to
        // g.boss when it is still the CURRENT ante's boss.
        let live_boss = g.blind.as_ref().and_then(|bl| bl.boss.as_ref());
        // v4 leak closure (i): the same window also covers PackOpen (a pack
        // opened in that shop leaked the next boss in v3).
        let v4 = self.config.is_v4();
        let post_boss = self.next_ante_hidden_in_obs();
        let boss_next_ante = if v4 {
            post_boss
        } else {
            g.state == State::Shop && g.blind_states.iter().all(|s| *s == BlindState::Upcoming)
        };
        let boss_key: Option<&str> = match live_boss {
            Some(b) => Some(b.key.as_str()),
            None if !boss_next_ante => Some(g.boss.as_str()),
            None => None,
        };
        o.global_ids[GID_BOSS] = boss_key.map(catalog::blind_id).unwrap_or(0);
        if let Some(bl) = &g.blind {
            o.global_ids[GID_BLIND] = catalog::blind_id(&bl.key);
        }
        // v4 leak closure (iii): the voucher of the next shop is shown only
        // while the shop is open (Shop, or a PackOpen entered from it).
        let voucher_visible =
            !self.config.is_v4() || matches!(g.state, State::Shop | State::PackOpen);
        if !g.voucher.is_empty() && voucher_visible {
            o.global_ids[GID_VOUCHER] = catalog::voucher_index(&g.voucher)
                .map(|i| i as i64 + 1)
                .unwrap_or(0);
        }
        let boss_static;
        let boss_ref: Option<&BossState> = match live_boss {
            Some(b) => Some(b),
            None => match boss_key {
                Some(k) if content::BLINDS.iter().any(|b| b.key == k && b.boss) => {
                    boss_static = BossState::new(k);
                    Some(&boss_static)
                }
                _ => None,
            },
        };
        if let Some(b) = boss_ref {
            gl[G_BOSS_ACTIVE] = live_boss.is_some() as u8 as f32;
            gl[G_BOSS_DISABLED] = b.disabled as u8 as f32;
            gl[G_BOSS_TRIGGERED] = b.triggered as u8 as f32;
            if let Some(s) = b.debuff_suit {
                gl[G_BOSS_SUIT + suit_index(s)] = 1.0;
            }
            gl[G_BOSS_FACE] = b.debuff_face as u8 as f32;
            gl[G_BOSS_HSIZE_GE] = b.h_size_ge.unwrap_or(0) as f32 / 5.0;
            gl[G_BOSS_SHOWDOWN] = content::BLINDS
                .iter()
                .find(|p| p.key == b.key.as_str())
                .map(|p| p.boss_showdown as u8 as f32)
                .unwrap_or(0.0);
            // obs v2 F3: boss restricts hand types (Eye/Mouth class), so the net
            // can generalize the per-type lock mask below.
            gl[G_BOSS_RESTRICTS_HT] =
                (b.name == "The Eye" || b.name == "The Mouth") as u8 as f32;
            // obs v2 F1: per-hand-type "locked now" mask. would_debuff_hand with
            // a full hand neutralizes the Psychic size gate, leaving only the
            // Eye/Mouth hand-type lock. Fair — the human sees these greyed out.
            for (i, &h) in HAND_TYPES.iter().enumerate() {
                if b.would_debuff_hand(MAX_HAND, h) {
                    gl[G_HANDTYPE_LOCKED + i] = 1.0;
                }
            }
        }

        // ---- unlock availability (domain-randomization observable) ----
        let mut unlocked = 0u32;
        for (i, &b) in self.unlock_bits.iter().take(N_UNLOCKABLE).enumerate() {
            if b {
                gl[G_UNLOCK_MASK + i] = 1.0;
                unlocked += 1;
            }
        }
        gl[G_UNLOCK_FRACTION] = unlocked as f32 / N_UNLOCKABLE as f32;

        // ---- selected-deck (Back) one-hot ----
        let did = g.deck_id as usize;
        if did < G_DECK_ID_LEN {
            gl[G_DECK_ID + did] = 1.0;
        }

        // ---- obs v4 (appended fields; all-zero in v3) ----
        if self.config.is_v4() {
            crate::obs_v4::fill_v4(self, o);
        }
        // ---- obs revision 5 (all-zero below it) ----
        if self.config.is_v5() {
            crate::obs_r5::fill_r5(self, o);
            self.fill_x5_globals(o);
        }
    }

    /// The global columns of `x5` (revision 5): the reach budget, how many held
    /// cards sit outside the play window, and how many hand cards / jokers /
    /// consumables / Voucher-Tag vouchers do not fit the token rows (a clipped
    /// card is neither shown nor addressable; the counters make the clipping
    /// visible to the net and to the tests).
    fn fill_x5_globals(&self, o: &mut ObsMut<'_>) {
        let g = &self.game;
        if g.state == State::GameOver {
            return;
        }
        let x = &mut o.x5[X5_G..X5_G + X5_G_LEN];
        if g.state == State::SelectingHand {
            x[X5G_REACH_LEFT] = (REACH_MAX - self.reach.len().min(REACH_MAX)) as f32 / REACH_MAX as f32;
        }
        x[X5G_OUTSIDE] = self.cards_outside_window() as f32 / 16.0;
        let clip = |n: usize, cap: usize| (n.saturating_sub(cap) as f32 / 8.0).min(1.0);
        x[X5G_CLIP_HAND] = clip(g.hand.len(), MAX_HAND_R5);
        x[X5G_CLIP_JOKERS] = clip(g.jokers.len(), MAX_JOKERS_R5);
        x[X5G_CLIP_CONS] = clip(g.consumables.len(), MAX_CONS_R5);
        if let Some(shop) = &g.shop {
            x[X5G_CLIP_VOUCHERS] = clip(shop.extra_vouchers.len(), MAX_EXTRA_VOUCHERS_R5);
        }
    }

    /// True while `g.boss`, `g.tag_small`/`g.tag_big` hold the NEXT ante's
    /// values that the player has not been shown yet: after a boss falls,
    /// `cash_out` redraws them and resets all three blinds to Upcoming; they
    /// are shown at the next blind-select screen. The window is the shop (and
    /// a pack opened in it) with all blinds Upcoming. This is the exact
    /// complement of `Game::blind_requirements().boss_known` in Shop/PackOpen
    /// (asserted by `tests/obs_v4.rs`). RoundEval right after the boss still
    /// holds the just-defeated boss, which is public.
    ///
    /// NOTE (documented finding): the real game's Run Info > Blinds tab
    /// (UI_definitions.lua `G.UIDEF.current_blinds`) reads `blind_choices` /
    /// `blind_tags` directly, which `cash_out` already replaced, so a human CAN
    /// look the next boss and tags up during the post-boss shop. Hiding them is
    /// a conservative choice (v3 already hid the boss in Shop), not an
    /// information the human lacks.
    pub fn next_ante_hidden(&self) -> bool {
        matches!(self.game.state, State::Shop | State::PackOpen)
            && self
                .game
                .blind_states
                .iter()
                .all(|s| *s == BlindState::Upcoming)
    }

    /// Whether the OBSERVATION hides the post-boss shop's next boss and tags:
    /// revisions 3 and 4 do (v3 only the boss, in Shop); revision 5 does not,
    /// because the game shows both (Run Info > Blinds reads `blind_choices` /
    /// `blind_tags`, which `cash_out` has already redrawn;
    /// the development log section 21).
    pub fn next_ante_hidden_in_obs(&self) -> bool {
        !self.config.is_v5() && self.config.is_v4() && self.next_ante_hidden()
    }
}

// ---------------------------------------------------------------------------
// Row fillers / id helpers
// ---------------------------------------------------------------------------

fn fill_card_row(row: &mut [f32], c: &Card) {
    row[C_PRESENT] = 1.0;
    if c.face_down {
        // Hidden info: keep position, zero identity (ENV_SPEC).
        row[C_FACE_DOWN] = 1.0;
        row[C_FORCED] = c.forced_selection as u8 as f32;
        return;
    }
    if (2..=14).contains(&c.id) {
        row[C_RANK + (c.id - 2) as usize] = 1.0;
    }
    row[C_SUIT + suit_index(c.suit)] = 1.0;
    row[C_ENH] = enhancement_id(c.enhancement) as f32;
    row[C_ED] = card_edition_id(c.edition) as f32;
    row[C_SEAL] = seal_id(c.seal) as f32;
    row[C_DEBUFF] = c.debuff as u8 as f32;
    row[C_FORCED] = c.forced_selection as u8 as f32;
    row[C_PLAYED_ANTE] = c.played_this_ante as u8 as f32;
    row[C_PERMA] = l2(c.perma_bonus);
}

/// Add one card's contribution to the reported draw-pile distribution:
/// its rank/suit bucket in `deck_remaining` and its enhancement / seal /
/// edition into the aux count vectors (deck_aux[3..19]). Rankless cards
/// (e.g. Stone, id outside 2..=14) contribute no rank/suit bucket. Used for
/// both the real draw pile and the face-down-hand fold.
/// obs v2 H1: a card carries a modifier (enhancement / seal / edition) that the
/// marginal histograms can't link to its rank+suit.
fn is_modified(c: &Card) -> bool {
    enhancement_id(c.enhancement) > 0 || seal_id(c.seal) > 0 || card_edition_id(c.edition) > 0
}

/// Canonical order for the deck-mod token list so its ordering carries no
/// draw-order information.
fn deck_mod_sort_key(c: &Card) -> (i64, i64, i64, i64, i64) {
    (
        c.id as i64,
        suit_index(c.suit) as i64,
        enhancement_id(c.enhancement) as i64,
        seal_id(c.seal) as i64,
        card_edition_id(c.edition) as i64,
    )
}

/// The revision-5 board columns of a deck-mod row as a sort key (perma bonus >= 0: its bits order
/// like the number).
fn deck_mod_board_key(c: &Card) -> (bool, bool, u64) {
    (c.debuff, c.played_this_ante, c.perma_bonus.max(0.0).to_bits())
}

/// Like `fill_card_row` but always reveals identity (the deck-mod pool is shown
/// as an unordered composition, so `face_down` slot-hiding does not apply) and
/// omits board-only columns (debuff / played_ante / perma).
fn fill_deck_mod_row(row: &mut [f32], c: &Card) {
    row[C_PRESENT] = 1.0;
    if (2..=14).contains(&c.id) {
        row[C_RANK + (c.id - 2) as usize] = 1.0;
    }
    row[C_SUIT + suit_index(c.suit)] = 1.0;
    row[C_ENH] = enhancement_id(c.enhancement) as f32;
    row[C_ED] = card_edition_id(c.edition) as f32;
    row[C_SEAL] = seal_id(c.seal) as f32;
}

/// Revision 5: the board columns the deck view shows for a card (Hiker's
/// permanent chips, a debuff, The Pillar's played mark) written into a
/// deck-mod row; the plain rows leave them zero.
fn fill_deck_mod_board_cols(row: &mut [f32], c: &Card) {
    row[C_DEBUFF] = c.debuff as u8 as f32;
    row[C_PLAYED_ANTE] = c.played_this_ante as u8 as f32;
    row[C_PERMA] = l2(c.perma_bonus);
}

pub(crate) fn fold_card_distribution(deck_remaining: &mut [f32], deck_aux: &mut [f32], c: &Card) {
    if (2..=14).contains(&c.id) {
        deck_remaining[suit_index(c.suit) * 13 + (c.id - 2) as usize] += 1.0;
    }
    let enh = enhancement_id(c.enhancement);
    if enh > 0 {
        deck_aux[3 + (enh - 1) as usize] += 1.0;
    }
    let s = seal_id(c.seal);
    if s > 0 {
        deck_aux[11 + (s - 1) as usize] += 1.0;
    }
    let e = card_edition_id(c.edition);
    if e > 0 {
        deck_aux[15 + (e - 1) as usize] += 1.0;
    }
}

fn fill_shop_row(shop: &mut [f32], ids: &mut [i64], row: usize, c: &GenCard, kind: usize) {
    ids[row] = catalog().id(&c.center_key);
    let r = &mut shop[row * F_SHOP..(row + 1) * F_SHOP];
    r[S_PRESENT] = 1.0;
    r[S_KIND + kind] = 1.0;
    r[S_COST] = l2(c.cost as f64);
    r[S_ED] = gen_edition_id(c.edition) as f32;
    // obs-v3: consumable-effect block so the agent sees a shop tarot/planet/
    // spectral's effect before buying. Zero for the other shop kinds.
    if kind == SHOP_KIND_CONSUMABLE {
        fill_consumable_effect(&mut r[S_EFFECT..S_EFFECT + F_CE], &c.center_key);
    }
}

/// Fill a shared `F_CE` consumable-effect block from the engine's static
/// `effect_features` lookup (obs-v3). Used by held-consumable, shop and pack
/// tokens so identical effects read identically wherever they appear.
fn fill_consumable_effect(row: &mut [f32], key: &str) {
    let e = cons::effect_features(key);
    row[CE_REMOVE] = e.remove_card_count as f32 / 5.0;
    row[CE_ADD] = e.add_card_count as f32 / 5.0;
    row[CE_PLANET] = e.is_planet as u8 as f32;
    row[CE_MONEY] = e.is_money as u8 as f32;
    row[CE_MONEY_AMT] = l2(e.money_amt as f64);
    row[CE_TARGET] = e.needs_target as u8 as f32;
}

pub fn shop_kind(key: &str) -> usize {
    match center_set(key).unwrap_or("Default") {
        "Joker" => SHOP_KIND_JOKER,
        "Tarot" | "Planet" | "Spectral" => SHOP_KIND_CONSUMABLE,
        "Enhanced" => SHOP_KIND_PLAYING_CARD,
        "Voucher" => SHOP_KIND_VOUCHER,
        _ => {
            if key == "c_base" {
                SHOP_KIND_PLAYING_CARD
            } else {
                SHOP_KIND_PACK
            }
        }
    }
}

pub fn suit_index(s: balatro_engine::card::Suit) -> usize {
    use balatro_engine::card::Suit::*;
    match s {
        Spades => 0,
        Hearts => 1,
        Clubs => 2,
        Diamonds => 3,
    }
}

pub fn enhancement_id(e: Enhancement) -> i64 {
    match e {
        Enhancement::None => 0,
        Enhancement::Bonus => 1,
        Enhancement::Mult => 2,
        Enhancement::Wild => 3,
        Enhancement::Glass => 4,
        Enhancement::Steel => 5,
        Enhancement::Stone => 6,
        Enhancement::Gold => 7,
        Enhancement::Lucky => 8,
    }
}

pub(crate) fn enhancement_id_from_center(key: &str) -> i64 {
    match key {
        "m_bonus" => 1,
        "m_mult" => 2,
        "m_wild" => 3,
        "m_glass" => 4,
        "m_steel" => 5,
        "m_stone" => 6,
        "m_gold" => 7,
        "m_lucky" => 8,
        _ => 0,
    }
}

pub fn card_edition_id(e: Option<CardEdition>) -> i64 {
    match e {
        None => 0,
        Some(CardEdition::Foil) => 1,
        Some(CardEdition::Holo) => 2,
        Some(CardEdition::Polychrome) => 3,
        Some(CardEdition::Negative) => 4,
    }
}

pub fn gen_edition_id(e: Option<GenEdition>) -> i64 {
    match e {
        None => 0,
        Some(GenEdition::Foil) => 1,
        Some(GenEdition::Holo) => 2,
        Some(GenEdition::Polychrome) => 3,
        Some(GenEdition::Negative) => 4,
    }
}

pub fn seal_id(s: Option<Seal>) -> i64 {
    match s {
        None => 0,
        Some(Seal::Gold) => 1,
        Some(Seal::Red) => 2,
        Some(Seal::Blue) => 3,
        Some(Seal::Purple) => 4,
    }
}

pub fn state_index(s: State) -> usize {
    match s {
        State::BlindSelect => 0,
        State::SelectingHand => 1,
        State::RoundEval => 2,
        State::Shop => 3,
        State::PackOpen => 4,
        State::GameOver => 5,
    }
}

fn blind_state_index(s: BlindState) -> usize {
    match s {
        BlindState::Select => 0,
        BlindState::Upcoming => 1,
        BlindState::Current => 2,
        BlindState::Defeated => 3,
        BlindState::Skipped => 4,
        BlindState::Hide => 5,
    }
}

fn pack_kind_index(kind: &str) -> usize {
    match kind {
        "Arcana" => 0,
        "Celestial" => 1,
        "Spectral" => 2,
        "Standard" => 3,
        _ => 4, // Buffoon
    }
}

pub fn hand_type_index(h: balatro_engine::hand_eval::HandType) -> usize {
    HAND_TYPES.iter().position(|&x| x == h).unwrap()
}

/// Enumerate k-combinations of `items` (ascending index order).
pub fn combos(items: &[usize], k: usize, f: &mut impl FnMut(&[usize])) {
    fn rec(items: &[usize], k: usize, start: usize, cur: &mut Vec<usize>, f: &mut impl FnMut(&[usize])) {
        if cur.len() == k {
            f(cur);
            return;
        }
        let need = k - cur.len();
        let mut i = start;
        while i + need <= items.len() {
            cur.push(items[i]);
            rec(items, k, i + 1, cur, f);
            cur.pop();
            i += 1;
        }
    }
    if k == 0 {
        f(&[]);
        return;
    }
    let mut cur = Vec::with_capacity(k);
    rec(items, k, 0, &mut cur, f);
}

/// Push all Play/Discard subsets that satisfy bounds + forced inclusion.
fn push_subsets(
    out: &mut Vec<Action>,
    selectable: &[usize],
    forced: &[usize],
    bounds: [i32; 2],
    play: bool,
    cap: usize,
) {
    let free: Vec<usize> = selectable
        .iter()
        .copied()
        .filter(|i| !forced.contains(i))
        .collect();
    for size in bounds[0].max(1) as usize..=bounds[1].max(0) as usize {
        if size < forced.len() {
            continue;
        }
        let extra = size - forced.len();
        combos(&free, extra, &mut |c| {
            if out.len() >= cap {
                return; // caller only wants the first `cap` actions
            }
            let mut subset: Vec<usize> = forced.to_vec();
            subset.extend_from_slice(c);
            subset.sort_unstable();
            out.push(if play {
                Action::Play(subset)
            } else {
                Action::Discard(subset)
            });
        });
    }
}

/// Voucher-Tag vouchers (`ShopState::extra_vouchers`) with the shop row that
/// shows them: unused card rows `SHOP_EXTRA_VOUCHER_ROW0..` (a real shop
/// fills at most 4 card rows). The first extra voucher is voucher index 1.
fn extra_voucher_rows(
    shop: &balatro_engine::item_gen::ShopState,
    cap: usize,
) -> Vec<(usize, &GenCard)> {
    shop.extra_vouchers
        .iter()
        .take(cap)
        .enumerate()
        .map(|(e, v)| {
            // The first two sit in the old shop rows 4 and 5 (unused by a real shop's
            // <= 4 cards); revision 5 shows the rest in `x5` rows, addressed as
            // `N_SHOP + r` (Buy index and `fill_obs` row).
            if e < N_EXTRA_VOUCHER_ROWS {
                (SHOP_EXTRA_VOUCHER_ROW0 + e, v)
            } else {
                (N_SHOP + e - N_EXTRA_VOUCHER_ROWS, v)
            }
        })
        .filter(|(row, _)| *row >= N_SHOP || *row >= shop.jokers.len())
        .collect()
}

/// Director's Cut / Retcon only unlock a paid boss reroll. Below revision 5 the
/// env has no action for it (`A_REROLL_BOSS` exists from revision 5), so buying
/// them would burn $10 for nothing and the env masks them out; at revision 5 the
/// action exists and both are buyable like any other voucher.
const INERT_IN_ENV_VOUCHERS: [&str; 2] = ["v_directors_cut", "v_retcon"];

fn voucher_buyable(g: &Game, v: &GenCard, v5: bool) -> bool {
    let afford = v.cost as f64 <= g.dollars - g.bankrupt_at;
    let inert = !v5 && INERT_IN_ENV_VOUCHERS.contains(&v.center_key.as_str());
    #[cfg(feature = "pick_trace")]
    if afford && inert {
        balatro_engine::pick_trace::note("INERT_VOUCHER_MASKED", true, &[]);
    }
    afford && !inert
}
