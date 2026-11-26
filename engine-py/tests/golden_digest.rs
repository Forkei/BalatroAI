//! Golden-trajectory digest: the safety net for every optimisation of the env
//! layer (masks caching, obs writer, packed array API, build profile, ...).
//!
//! ~600 deterministic episodes (all 15 decks, all 8 stakes, fresh/full/random
//! unlock sets, reward-shaping / endless / step-cap / forced-boss variants) are
//! driven through `EnvCore` by a SplitMix64-seeded scripted+random policy. At
//! EVERY step a 64-bit digest folds in: all 15 observation arrays (exact bit
//! patterns), all mask arrays, the reward bits, terminated / truncated and a few
//! raw game fields. One row per episode is compared against
//! `tests/fixtures/golden_digest.tsv`.
//!
//! `GOLDEN_REGEN=v3 cargo test --release --test golden_digest golden_digest -- --nocapture`
//! rewrites the fixture. NEVER regenerate to make a refactor pass: the digest
//! must stay byte-identical across every performance change.
//!
//! ENV REVISION 5 (2026-11): `golden_digest_v5.tsv` is the same matrix at obs_version 5 (the
//! revision-4 fold plus the revision-5 arrays and all 19 action-type mask entries). The
//! revisions 3 / 4 folds are untouched: they fold the first 17 entries of the action-type mask
//! (`reroll_boss` and `reach` are always false below revision 5), so their fixtures are the
//! originals, row for row. Revision 5 also switches `auto_card_order` and `ordered_targets` on
//! (section 24): the fixture was re-recorded for that, and `GOLDEN_NO_AUTO_CARD_ORDER=1
//! GOLDEN_NO_ORDERED_TARGETS=1` reproduces the previous recording row for row (the proof that the
//! card keys are the only change).
//!
//! Two fixtures over the SAME episode matrix: `golden_digest.tsv` (obs_version 3,
//! legacy: the original fold, untouched by the v4 work) and
//! `golden_digest_v4.tsv` (obs_version 4: additionally folds the six appended v4
//! obs arrays and the consecutive-joker-move counter every step). The v4 fixture
//! may only change for an explained behaviour change; regenerate with
//! `GOLDEN_REGEN=v4 cargo test --release --test golden_digest golden_digest_v4`.
//!
//! HAND WINDOW (2026-11): the v4 fixture was regenerated once, when `sub_play`
//! grew from 218 to 637 rows (every episode's digest folds the array length and
//! its zero rows) and the play / discard head started to address 10 hand slots.
//! `golden_digest_v4_prewindow.tsv` is the fixture as it was BEFORE that change;
//! `golden_digest_v4_legacy_view` replays the whole matrix with
//! `precise_facedown = false`, folds `sub_play` over its first 218 rows only and
//! must reproduce that old fixture row for row, except in exactly the episodes
//! that ever held more than 8 cards (where the window rows, `g_pv` over the
//! larger table and the Cerulean Bell permutation legitimately differ).
//!
//! JOKER-BRANCH SWEEP (2026-11): exactly one row of `golden_digest_v4_prewindow.tsv` (224,
//! seed USPJCBSS, 9b5d75d6a5d128ef -> 6711dd372e13a754) was rewritten for the Bootstraps / dollar-buffer
//! fix (`FIX:bootstraps` in the pick_trace). Proof that nothing else moved: this test passes on the
//! ORIGINAL rows with `--features legacy_sweep_fixes` (596 small-hand episodes identical), and the
//! new digest equals the one the sweep branch produced on its own (before the hand window existed).

//! ADVERSARIAL REVIEW (2026-11): 17 of 684 rows moved in `golden_digest.tsv` and `golden_digest_v4.tsv`
//! (rows 28 42 56 100 115 175 201 296 331 371 449 470 553 559 564 574 579) and 13 rows of
//! `golden_digest_v4_prewindow.tsv` (the same minus 201, 553, 559, 564, which held more than 8 cards and keep
//! their recorded rows). Cause, from the pick_trace: 14 episodes `FIX:set_ability_played_mark` (set_ability
//! drops The Pillar's `played_this_ante` mark, so an enhancement Tarot / Midas Mask / Vampire frees a card the
//! Pillar would have debuffed) and 3 `FIX:boss_debuff_refresh` (296, 331, 574: Blind:debuff_card re-run after a
//! joker add / remove). Proof that nothing else moved: this test passes on the ORIGINAL rows (git history)
//! with `--features legacy_review_fixes`. `GOLDEN_REGEN=v4_prewindow` rewrites the <= 8-card rows of the
//! pre-window fixture (the hand > 8 rows stay as recorded).

//! FIRST LOCKSTEP ON A FULLY UNLOCKED PROFILE (2026-11, the development log 29.28): the round that loses the run now counts a
//! perishable tally down (state_events.lua:99-110 runs before the game-over branch at :115). 16 of 684 rows moved in
//! `golden_digest.tsv` and `golden_digest_v4.tsv` (378 393 399 406 411 412 438 440 442 443 445 510 585 586 587 681), 17 in
//! `golden_digest_v5.tsv` (the same minus 445, plus 477 and 513) and 14 rows of `golden_digest_v4_prewindow.tsv` (the v4 rows
//! minus 393 and 399, which held more than 8 cards and keep their recorded rows). Cause, from the pick_trace: every moved row is an
//! episode with a `FIX:gameover_perishable` event (18 episodes carry it over the four fixtures; nothing else moved). Proof that nothing
//! else changed: this test passes on the ORIGINAL rows (git history) with `--features legacy_gameover_ticks`.

use balatro_engine::game::{BlindKind, State};
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, Masks, Obs, UnlockMode};

use std::collections::BTreeMap;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Deterministic RNG + hash
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Uniform f64 in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Order-sensitive 64-bit word hash (multiply-xorshift fold).
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }
    #[inline]
    fn word(&mut self, w: u64) {
        let mut h = self.0 ^ w;
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 32;
        self.0 = h;
    }
    fn f32s(&mut self, v: &[f32]) {
        self.word(v.len() as u64);
        for &x in v {
            self.word(x.to_bits() as u64);
        }
    }
    fn i64s(&mut self, v: &[i64]) {
        self.word(v.len() as u64);
        for &x in v {
            self.word(x as u64);
        }
    }
    fn bools(&mut self, v: &[bool]) {
        // Pack up to 64 flags per word.
        self.word(v.len() as u64);
        for chunk in v.chunks(64) {
            let mut w = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                w |= (b as u64) << i;
            }
            self.word(w);
        }
    }
    fn i32s(&mut self, v: &[i32]) {
        self.word(v.len() as u64);
        for &x in v {
            self.word(x as u32 as u64);
        }
    }
    fn obs(&mut self, o: &Obs) {
        self.f32s(&o.hand);
        self.i64s(&o.jokers_id);
        self.f32s(&o.jokers);
        self.i64s(&o.consumables_id);
        self.f32s(&o.consumables);
        self.i64s(&o.shop_id);
        self.f32s(&o.shop);
        self.i64s(&o.pack_id);
        self.f32s(&o.pack);
        self.f32s(&o.pack_effect);
        self.f32s(&o.deck_remaining);
        self.f32s(&o.deck_aux);
        self.f32s(&o.deck_mods);
        self.f32s(&o.global);
        self.i64s(&o.global_ids);
    }
    /// obs v4 fold: the six appended arrays (only folded for obs_version 4, so
    /// the v3 digest stays the original byte-for-byte).
    fn obs_v4(&mut self, o: &Obs) {
        self.f32s(&o.sub_play);
        self.f32s(&o.g_pv);
        self.f32s(&o.shop_x);
        self.f32s(&o.pack_x);
        self.f32s(&o.jokers_x);
        self.f32s(&o.g_x);
    }
    /// obs revision 5 fold: the appended arrays (`g_r5`, `tok_r5`, and the reach / capacity
    /// rows `x5` / `x5_id`).
    fn obs_v5(&mut self, o: &Obs) {
        self.f32s(&o.g_r5);
        self.f32s(&o.tok_r5);
        self.f32s(&o.x5);
        self.i64s(&o.x5_id);
    }
    /// `all_types`: revision 5 folds all 19 action-type entries and the entries past the old
    /// capacities; below it only the 17 entries the older fixtures were recorded with (entries
    /// 17 and 18, reroll_boss and reach, are always false there).
    fn masks(&mut self, m: &Masks, all_types: bool) {
        if all_types {
            self.bools(&m.action_type);
            self.bools(&m.card_x);
            self.bools(&m.card_forced_x);
            self.bools(&m.joker_sell_x);
            self.bools(&m.joker_move_x);
            self.bools(&m.consumable_sell_x);
            self.bools(&m.consumable_use_x);
            self.bools(&m.shop_buy_x);
            let bx: Vec<i32> = m.use_target_bounds_x.iter().flatten().copied().collect();
            self.i32s(&bx);
        } else {
            assert!(!m.action_type[17] && !m.action_type[18], "revision 5 actions are legal below revision 5");
            self.bools(&m.action_type[..17]);
        }
        self.bools(&m.card);
        self.bools(&m.card_forced);
        self.bools(&m.joker_sell);
        self.bools(&m.joker_move);
        self.bools(&m.consumable_sell);
        self.bools(&m.consumable_use);
        self.bools(&m.shop_buy);
        self.bools(&m.shop_buy_and_use);
        self.bools(&m.pack_open);
        self.bools(&m.pack_pick);
        let sb: Vec<i32> = m.select_bounds.iter().flatten().copied().collect();
        self.i32s(&sb);
        let tb: Vec<i32> = m.use_target_bounds.iter().flatten().copied().collect();
        self.i32s(&tb);
    }
}

// ---------------------------------------------------------------------------
// Episode matrix
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct EpCfg {
    deck: u8,
    stake: u8,
    unlock: UnlockMode,
    /// 0 = plain, 1 = reward shaping (all coefs non-zero), 2 = endless,
    /// 3 = short step cap (truncation), 4 = forced boss, 5 = shaping + endless,
    /// 6/7/8 = constructed start state (start / hand / shop rung builders) so
    /// late antes, strong jokers and boss walls are covered.
    flavor: u8,
    seed: String,
    policy_seed: u64,
}

fn unlock_name(u: UnlockMode) -> &'static str {
    match u {
        UnlockMode::Fresh => "fresh",
        UnlockMode::Full => "full",
        UnlockMode::Random => "random",
    }
}

fn build_matrix() -> Vec<EpCfg> {
    let unlocks = [UnlockMode::Fresh, UnlockMode::Full, UnlockMode::Random];
    let mut eps: Vec<EpCfg> = Vec::new();
    let mut n = 0u64;
    let mut push = |eps: &mut Vec<EpCfg>, deck: u8, stake: u8, unlock: UnlockMode, flavor: u8| {
        n += 1;
        eps.push(EpCfg {
            deck,
            stake,
            unlock,
            flavor,
            seed: seed_from_int(7_000_000 + n),
            policy_seed: 0xD16E_5700_0000_0000 ^ n.wrapping_mul(0x9E37_79B9),
        });
    };
    // All 15 decks at stake 1 x 3 unlock modes x 6 seeds = 270.
    for deck in 0..15u8 {
        for &u in &unlocks {
            for _ in 0..6 {
                push(&mut eps, deck, 1, u, 0);
            }
        }
    }
    // All 8 stakes on Red x 3 unlock modes x 6 seeds = 144.
    for stake in 1..=8u8 {
        for &u in &unlocks {
            for _ in 0..6 {
                push(&mut eps, 0, stake, u, 0);
            }
        }
    }
    // Flavor variants spread over decks/stakes: flavors 1-5 x 36, then the
    // constructed-start-state flavors 6-8 (late-ante coverage) x 30.
    for flavor in 1..=8u8 {
        let per = if flavor <= 5 { 36u8 } else { 30u8 };
        for k in 0..per {
            let deck = (k * 7 + flavor) % 15;
            let stake = 1 + (k / 4) % 8;
            push(&mut eps, deck, stake, unlocks[(k % 3) as usize], flavor);
        }
    }
    eps
}

fn make_config(c: &EpCfg, version: u8, legacy: bool) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(version);
    cfg.precise_facedown = !legacy;
    // Attribution knobs (the development log section 24): at revision 5 the card-arrangement keys
    // are on; `GOLDEN_NO_AUTO_CARD_ORDER` / `GOLDEN_NO_ORDERED_TARGETS` switch one off again, so
    // the recorded digest can be reproduced piece by piece. Unset = the revision's own defaults.
    if std::env::var_os("GOLDEN_NO_AUTO_CARD_ORDER").is_some() {
        cfg.auto_card_order = false;
    }
    if std::env::var_os("GOLDEN_NO_ORDERED_TARGETS").is_some() {
        cfg.ordered_targets = false;
    }
    cfg.deck = c.deck;
    cfg.stake = c.stake;
    cfg.unlock_mode = c.unlock;
    cfg.max_steps = 400;
    match c.flavor {
        1 | 5 => {
            cfg.reward.score_coef = 0.05;
            cfg.reward.money_coef = 0.01;
            cfg.reward.deck_quality_coef = 0.02;
            cfg.reward.step_penalty = 0.001;
            if c.flavor == 5 {
                cfg.endless = true;
            }
        }
        2 => cfg.endless = true,
        3 => cfg.max_steps = 37,
        4 => cfg.force_boss = Some("bl_eye".to_string()),
        _ => {}
    }
    cfg
}

// ---------------------------------------------------------------------------
// Policy: scripted + uniform random legal
// ---------------------------------------------------------------------------

fn type_name(i: usize) -> &'static str {
    [
        "select_blind", "skip_blind", "play", "discard", "sell_joker", "sell_consumable",
        "use_consumable", "move_joker", "buy", "buy_and_use", "reroll", "open_pack",
        "pick_pack_card", "skip_pack", "cash_out", "end_shop", "rearrange_hand", "reroll_boss",
        "reach",
    ][i]
}

fn pick_action(e: &EnvCore, rng: &mut SplitMix64) -> Action {
    let g = &e.game;
    // Uniform random legal action for coverage of the long tail. Rare while
    // playing hands (a random play usually loses the run), common elsewhere.
    let p_uniform = if g.state == State::SelectingHand { 0.03 } else { 0.15 };
    let uniform = rng.unit() < p_uniform;
    if !uniform {
        match g.state {
            State::BlindSelect => {
                // Revision 5 only (the action is masked below it, so the older
                // matrices draw nothing here): reroll the boss when the real button is on.
                if e.masks().action_type[balatro_env::spec::A_REROLL_BOSS] && rng.unit() < 0.35 {
                    return Action::RerollBoss;
                }
                if rng.unit() < 0.08 {
                    let legal = e.legal_actions();
                    if legal.contains(&Action::SkipBlind) {
                        return Action::SkipBlind;
                    }
                }
                return Action::SelectBlind;
            }
            State::RoundEval => return Action::CashOut,
            State::SelectingHand => {
                let r = rng.unit();
                let (subset, est) = solver::best_play(&g.hand, &g.levels, g.eval_ctx());
                let need = g
                    .blind
                    .as_ref()
                    .map(|b| (b.chips - g.chips).max(0.0))
                    .unwrap_or(0.0)
                    / g.hands_left.max(1) as f64;
                if g.discards_left > 0 && g.hands_left > 1 && est < need && r < 0.85 {
                    // Weak hand: discard everything outside the best subset.
                    let keep: Vec<usize> = subset.clone();
                    let mut idx: Vec<usize> =
                        (0..g.hand.len().min(8)).filter(|i| !keep.contains(i)).collect();
                    idx.truncate(5);
                    if !idx.is_empty() {
                        let a = Action::Discard(idx);
                        if e.validate(&a).is_ok() {
                            return a;
                        }
                    }
                } else if g.discards_left > 0 && r > 0.93 {
                    // Occasional random discard of 1..=5 leading cards.
                    let n = g.hand.len().min(8);
                    if n > 0 {
                        let k = 1 + rng.below(5.min(n));
                        let mut idx: Vec<usize> = (0..n).collect();
                        for i in 0..k {
                            let j = i + rng.below(n - i);
                            idx.swap(i, j);
                        }
                        idx.truncate(k);
                        idx.sort_unstable();
                        let a = Action::Discard(idx);
                        if e.validate(&a).is_ok() {
                            return a;
                        }
                    }
                }
                let a = Action::Play(subset);
                if e.validate(&a).is_ok() {
                    return a;
                }
                // else fall through to the generic legal-action branch below
            }
            State::Shop | State::PackOpen => {}
            State::GameOver => unreachable!(),
        }
    }
    let legal = e.legal_actions();
    assert!(!legal.is_empty(), "no legal action in state {:?}", g.state);
    if uniform {
        return legal[rng.below(legal.len())].clone();
    }
    // Weighted pick by action category.
    let weight = |a: &Action| -> f64 {
        match (g.state, a) {
            (State::Shop, Action::EndShop) => 1.5,
            (State::Shop, Action::Buy(_)) => 14.0,
            (State::Shop, Action::BuyAndUse(_)) => 3.0,
            (State::Shop, Action::OpenPack(_)) => 4.0,
            (State::Shop, Action::Reroll) => 1.5,
            (State::Shop, Action::SellJoker(_)) => 0.15,
            (State::Shop, Action::SellConsumable(_)) => 0.2,
            (State::Shop, Action::UseConsumable(..)) => 1.0,
            (State::Shop, Action::MoveJoker(..)) => 0.05,
            (State::PackOpen, Action::PickPackCard(..)) => 5.0,
            (State::PackOpen, Action::SkipPack) => 0.7,
            (State::PackOpen, Action::UseConsumable(..)) => 0.5,
            (State::PackOpen, Action::SellJoker(_) | Action::SellConsumable(_)) => 0.05,
            (State::PackOpen, Action::MoveJoker(..)) => 0.05,
            (State::SelectingHand, Action::Play(_)) => 0.02,
            (State::SelectingHand, Action::Discard(_)) => 0.02,
            (State::SelectingHand, Action::UseConsumable(..)) => 0.5,
            (State::SelectingHand, Action::SellJoker(_)) => 0.001,
            (State::SelectingHand, Action::SellConsumable(_)) => 0.001,
            (State::SelectingHand, Action::MoveJoker(..)) => 0.001,
            _ => 0.01,
        }
    };
    let total: f64 = legal.iter().map(weight).sum();
    let mut t = rng.unit() * total;
    for a in &legal {
        t -= weight(a);
        if t <= 0.0 {
            return a.clone();
        }
    }
    legal.last().unwrap().clone()
}

// ---------------------------------------------------------------------------
// One episode
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Stats {
    episodes: usize,
    steps: u64,
    ante_ge: [usize; 10], // episodes whose max ante >= k
    shop_steps: u64,
    pack_steps: u64,
    consumable_steps: u64,
    boss_steps: u64,
    won: usize,
    terminated: usize,
    truncated: usize,
    types: BTreeMap<usize, u64>,
}

struct EpResult {
    steps: u32,
    final_ante: i32,
    digest: u64,
    /// Largest hand the episode ever held.
    max_hand: usize,
}

/// Fold one observation (+ the v4 extras and joker-move counter for v4).
/// `legacy`: fold `sub_play` over the ORIGINAL 218 rows only (the pre-window
/// layout); the masks are the policy's (window-slot) masks either way.
fn fold_state(d: &mut Digest, e: &EnvCore, version: u8, legacy: bool) {
    let o = e.obs();
    d.obs(&o);
    if version >= 4 {
        if legacy {
            let mut o = o;
            o.sub_play.truncate(balatro_env::spec::N_SUB_BASE * balatro_env::spec::F_SUB_PLAY);
            d.obs_v4(&o);
        } else {
            d.obs_v4(&o);
        }
        d.word(e.joker_moves as u64);
    }
    if version >= 5 {
        d.obs_v5(&e.obs());
    }
    d.masks(&e.obs_masks(), version >= 5);
}

fn run_episode(c: &EpCfg, st: &mut Stats, version: u8) -> EpResult {
    run_episode_mode(c, st, version, false)
}

fn run_episode_mode(c: &EpCfg, st: &mut Stats, version: u8, legacy: bool) -> EpResult {
    let mut e = EnvCore::new(make_config(c, version, legacy));
    e.reset(&c.seed);
    let mut rng = SplitMix64(c.policy_seed);
    apply_start_state(&mut e, c, &mut rng);
    let mut d = Digest::new();
    let mut max_hand = e.game.hand.len();
    fold_state(&mut d, &e, version, legacy);
    let mut steps = 0u32;
    #[cfg(feature = "pick_trace")]
    let mut recent: Vec<&'static str> = Vec::new();
    let mut max_ante = e.game.ante;
    while steps < 400 && !e.done {
        let g = &e.game;
        match g.state {
            State::Shop => st.shop_steps += 1,
            State::PackOpen => st.pack_steps += 1,
            State::SelectingHand => {
                if g.blind.as_ref().is_some_and(|b| b.kind == BlindKind::Boss) {
                    st.boss_steps += 1;
                }
            }
            _ => {}
        }
        let a = pick_action(&e, &mut rng);
        #[cfg(feature = "pick_trace")]
        {
            recent.push(type_name(a.type_index()));
            if recent.len() > 14 {
                recent.remove(0);
            }
        }
        *st.types.entry(a.type_index()).or_default() += 1;
        if matches!(a, Action::UseConsumable(..) | Action::PickPackCard(..) | Action::BuyAndUse(_))
        {
            st.consumable_steps += 1;
        }
        let out = e.step(&a).expect("policy picked an illegal action");
        steps += 1;
        // DIAGNOSTIC (feature `pick_trace`): report every joker/consumable pick
        // whose creation-ordered pool differs from slot order, with its step.
        #[cfg(feature = "pick_trace")]
        for (kind, differs, ids) in balatro_engine::pick_trace::take() {
            if differs {
                println!(
                    "PICKTRACE\tdeck={}\tstake={}\tunlock={}\tflavor={}\tseed={}\tstep={}\tkind={}\tpool_sort_ids_in_slot_order={}\tlast_actions={}",
                    c.deck, c.stake, unlock_name(c.unlock), c.flavor, c.seed, steps, kind, ids,
                    recent.join(",")
                );
            }
        }
        // Fold step results.
        d.word(out.reward.to_bits());
        d.word(out.terminated as u64 | (out.truncated as u64) << 1 | (out.blind_cleared as u64) << 2);
        let g = &e.game;
        d.word(g.ante as u32 as u64 | (g.round as u32 as u64) << 32);
        d.word(g.chips.to_bits());
        d.word(g.dollars.to_bits());
        fold_state(&mut d, &e, version, legacy);
        max_hand = max_hand.max(g.hand.len());
        max_ante = max_ante.max(g.ante);
        if out.terminated || out.truncated {
            st.terminated += out.terminated as usize;
            st.truncated += out.truncated as usize;
            st.won += g.won as usize;
        }
    }
    st.episodes += 1;
    st.steps += steps as u64;
    for k in 0..10 {
        if max_ante >= k as i32 {
            st.ante_ge[k] += 1;
        }
    }
    EpResult {
        steps,
        final_ante: e.game.ante,
        digest: d.0,
        max_hand,
    }
}

const STRONG_JOKERS: [&str; 12] = [
    "j_joker", "j_blueprint", "j_baron", "j_cavendish", "j_steel_joker", "j_fibonacci",
    "j_greedy_joker", "j_lusty_joker", "j_photograph", "j_hologram", "j_brainstorm",
    "j_ride_the_bus",
];

/// Flavors 6-8: overwrite the fresh run with a constructed start state (the
/// same builders the reverse-curriculum uses), driven by the episode RNG.
fn apply_start_state(e: &mut EnvCore, c: &EpCfg, rng: &mut SplitMix64) {
    if c.flavor < 6 {
        return;
    }
    let nj = 2 + rng.below(4);
    let jokers: Vec<String> = (0..nj)
        .map(|_| STRONG_JOKERS[rng.below(STRONG_JOKERS.len())].to_string())
        .collect();
    let levels = vec![("Flush".to_string(), 3 + rng.below(8) as i32)];
    let ante = 4 + rng.below(5) as i32;
    match c.flavor {
        6 => e
            .build_start_rung(&jokers, &[], &[], &levels, ante, ante + rng.below(2) as i32, 40.0 + rng.below(40) as f64, "bl_ox", 6)
            .expect("start rung"),
        7 => {
            e.game.select_blind();
            let cons = vec!["c_chariot".to_string(), "c_mercury".to_string()];
            e.build_hand_rung(&jokers, &[], &cons, &levels, Some(ante), None, 7)
                .expect("hand rung");
        }
        _ => {
            let shop_jokers = vec!["j_blueprint".to_string(), "j_baron".to_string()];
            e.build_shop_rung(&jokers, &[], &shop_jokers, ante, 50.0, "bl_ox", 8)
                .expect("shop rung");
        }
    }
}

fn row_prefix(i: usize, c: &EpCfg) -> String {
    format!(
        "{i}\tdeck={}\tstake={}\tunlock={}\tflavor={}\tseed={}",
        c.deck,
        c.stake,
        unlock_name(c.unlock),
        c.flavor,
        c.seed
    )
}

const FIXTURE: &str = include_str!("fixtures/golden_digest.tsv");
const FIXTURE_V4: &str = include_str!("fixtures/golden_digest_v4.tsv");
const FIXTURE_V5: &str = include_str!("fixtures/golden_digest_v5.tsv");

#[test]
fn golden_digest() {
    run_golden(3, FIXTURE, "golden_digest.tsv");
}

#[test]
fn golden_digest_v4() {
    run_golden(4, FIXTURE_V4, "golden_digest_v4.tsv");
}

/// Env revision 5 over the same matrix: records its own digests (`GOLDEN_REGEN=v5`).
#[test]
fn golden_digest_v5() {
    run_golden(5, FIXTURE_V5, "golden_digest_v5.tsv");
}

const FIXTURE_V4_PREWINDOW: &str = include_str!("fixtures/golden_digest_v4_prewindow.tsv");

/// The pre-window fixture is reproduced bit for bit by the current build (legacy
/// view: strict face-down rule, `sub_play` folded over its first 218 rows) in
/// every episode that never held more than 8 cards; the episodes that did are
/// the only ones allowed to differ (and must differ only there).
#[test]
fn golden_digest_v4_legacy_view() {
    let eps = build_matrix();
    let nthreads: usize = std::env::var("GOLDEN_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let chunk = eps.len().div_ceil(nthreads);
    let results: Vec<Vec<(usize, EpResult)>> = std::thread::scope(|s| {
        let handles: Vec<_> = eps
            .chunks(chunk)
            .enumerate()
            .map(|(ci, part)| {
                s.spawn(move || {
                    let mut local = Stats::default();
                    part.iter()
                        .enumerate()
                        .map(|(k, c)| (ci * chunk + k, run_episode_mode(c, &mut local, 4, true)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut flat: Vec<(usize, EpResult)> = results.into_iter().flatten().collect();
    flat.sort_by_key(|(i, _)| *i);
    let want: Vec<&str> = FIXTURE_V4_PREWINDOW.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(want.len(), flat.len());
    let (mut same_small, mut same_big, mut diff_small, mut diff_big) = (0, 0, 0, 0);
    let mut bad = Vec::new();
    // `GOLDEN_REGEN=v4_prewindow`: rewrite the rows of the episodes that never held more than 8
    // cards (the only ones this fixture is a proof for); the hand>8 rows are kept as recorded.
    let mut regen_rows: Vec<String> = Vec::new();
    for ((i, r), w) in flat.iter().zip(want.iter()) {
        let got = format!(
            "{}\tsteps={}\tfinal_ante={}\tdigest={:016x}",
            row_prefix(*i, &eps[*i]),
            r.steps,
            r.final_ante,
            r.digest
        );
        let big = r.max_hand > 8;
        regen_rows.push(if big { (*w).to_string() } else { got.clone() });
        match (got == *w, big) {
            (true, false) => same_small += 1,
            (true, true) => same_big += 1,
            (false, true) => diff_big += 1,
            (false, false) => {
                diff_small += 1;
                bad.push(format!("want {w}\n got  {got}"));
            }
        }
    }
    if std::env::var("GOLDEN_REGEN").is_ok_and(|v| v == "v4_prewindow") {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/golden_digest_v4_prewindow.tsv");
        std::fs::write(path, regen_rows.join("
") + "
").unwrap();
        println!("GOLDEN_REGEN: wrote {} rows to {path}", regen_rows.len());
    }
    println!(
        "legacy view vs pre-window fixture: hand<=8 episodes identical {same_small} / differing {diff_small}; \
         hand>8 episodes identical {same_big} / differing {diff_big}"
    );
    assert!(
        bad.is_empty(),
        "{} episodes that never held more than 8 cards differ from the pre-window golden digest:\n{}",
        bad.len(),
        bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(same_small >= 450, "only {same_small} small-hand episodes compared");
    assert!(diff_big > 0, "no episode held more than 8 cards: the test proves nothing about them");
}

fn run_golden(version: u8, fixture: &str, fixture_name: &str) {
    let eps = build_matrix();
    assert!(eps.len() >= 590, "matrix shrank: {}", eps.len());
    let mut st = Stats::default();
    let mut rows: Vec<String> = Vec::with_capacity(eps.len());
    // Episodes are independent: run them across a few threads (the digest of
    // each depends only on its own config, so order of execution is irrelevant).
    let nthreads: usize = std::env::var("GOLDEN_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let chunk = eps.len().div_ceil(nthreads);
    let results: Vec<(Vec<(usize, EpResult)>, Stats)> = std::thread::scope(|s| {
        let handles: Vec<_> = eps
            .chunks(chunk)
            .enumerate()
            .map(|(ci, part)| {
                s.spawn(move || {
                    let mut local = Stats::default();
                    let rs: Vec<(usize, EpResult)> = part
                        .iter()
                        .enumerate()
                        .map(|(k, c)| (ci * chunk + k, run_episode(c, &mut local, version)))
                        .collect();
                    (rs, local)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut flat: Vec<(usize, EpResult)> = Vec::new();
    for (rs, local) in results {
        flat.extend(rs);
        st.episodes += local.episodes;
        st.steps += local.steps;
        for k in 0..10 {
            st.ante_ge[k] += local.ante_ge[k];
        }
        st.shop_steps += local.shop_steps;
        st.pack_steps += local.pack_steps;
        st.consumable_steps += local.consumable_steps;
        st.boss_steps += local.boss_steps;
        st.won += local.won;
        st.terminated += local.terminated;
        st.truncated += local.truncated;
        for (k, v) in local.types {
            *st.types.entry(k).or_default() += v;
        }
    }
    flat.sort_by_key(|(i, _)| *i);
    for (i, r) in &flat {
        rows.push(format!(
            "{}\tsteps={}\tfinal_ante={}\tdigest={:016x}",
            row_prefix(*i, &eps[*i]),
            r.steps,
            r.final_ante,
            r.digest
        ));
    }

    // ---- coverage report ----
    let mut rep = String::new();
    writeln!(
        rep,
        "golden digest coverage: {} episodes, {} steps | ante>=4: {} ante>=6: {} ante>=8: {} | \
         won {} terminated {} truncated {}",
        st.episodes, st.steps, st.ante_ge[4], st.ante_ge[6], st.ante_ge[8], st.won,
        st.terminated, st.truncated
    )
    .unwrap();
    writeln!(
        rep,
        "  shop steps {} | pack steps {} | consumable-action steps {} | boss-hand steps {}",
        st.shop_steps, st.pack_steps, st.consumable_steps, st.boss_steps
    )
    .unwrap();
    write!(rep, "  action histogram:").unwrap();
    for t in 0..=15usize {
        write!(rep, " {}={}", type_name(t), st.types.get(&t).copied().unwrap_or(0)).unwrap();
    }
    println!("{rep}");

    // Every action type except the reserved rearrange must be exercised (the boss
    // reroll too, from revision 5).
    let used: Vec<usize> = if version >= 5 { (0..=15).chain([17]).collect() } else { (0..=15).collect() };
    for t in used {
        assert!(
            st.types.get(&t).copied().unwrap_or(0) > 0,
            "action type {} ({}) never exercised",
            t,
            type_name(t)
        );
    }
    assert!(st.won > 0, "no episode reached the win path");
    assert!(st.ante_ge[4] >= 60, "too few episodes reach ante 4");

    let fixture_path = format!("{}/tests/fixtures/{fixture_name}", env!("CARGO_MANIFEST_DIR"));
    if std::env::var("GOLDEN_REGEN").is_ok_and(|v| v == format!("v{version}")) {
        let mut text = rows.join("\n");
        text.push('\n');
        std::fs::write(&fixture_path, text).expect("write fixture");
        println!("GOLDEN_REGEN: wrote {} rows to {fixture_path}", rows.len());
        return;
    }
    let want: Vec<&str> = fixture.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(want.len(), rows.len(), "fixture row count differs");
    let mut bad = Vec::new();
    for (w, g) in want.iter().zip(rows.iter()) {
        if w != g {
            bad.push(format!("want {w}\n got  {g}"));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} episodes diverged from the golden digest; first few:\n{}",
        bad.len(),
        rows.len(),
        bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n")
    );
}
