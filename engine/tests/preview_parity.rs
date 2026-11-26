//! Correctness proof for the score preview (`engine/src/preview.rs`).
//!
//! A scripted + random driver plays full runs across all 15 decks at stakes
//! 1 and 8, with randomly injected jokers (all implemented kinds, random
//! editions), randomly enhanced decks (Stone / Glass / Steel / Lucky / ...),
//! every boss blind forced in rotation, Oops!-style probability doubling and
//! levelled hands. At every hand-selection state it asserts:
//!
//! 1. EXACT mode (cloned real rng, replayed `press_play`) is BIT-EQUAL to an
//!    actual `Game::play` on a clone: hand type, chips, mult, score, dollars,
//!    debuffed flag, Ox flag, clears_blind.
//! 2. The luck-free preview is bit-equal to the real play whenever no
//!    RNG-dependent effect is involved. PREDICATE (exact, mechanical):
//!    `P(state, play)` := the exact-mode scoring pass performed zero PRNG
//!    draws (stream-state digest unchanged) AND the pre-scoring `press_play`
//!    is not random (not The Hook with held cards). Under `P` the luck-free
//!    result must equal the real one; `luck_dependent` /
//!    `pre_scoring_random` must agree with the exact run's observation
//!    (a draw requested by the luck-free pass <=> the real pass drew).
//! 3. Always (luck or not): hand type, debuffed flag, scoring mask, validity
//!    equal exact mode.
//! 4. Previews never mutate anything: full `Game` Debug state + RNG digest
//!    are identical before/after `preview_subsets` + exact previews, and the
//!    subsequent real play's result equals the play simulated on a clone
//!    made BEFORE any preview ran.
//! 5. `preview_subsets()` rows equal per-subset `preview_play`, and
//!    validity equals an independently written brute-force of the
//!    environment's selection rules.

use balatro_engine::card::{Card, Edition as CardEdition, Enhancement, Seal};
use balatro_engine::content;
use balatro_engine::game::{BlindKind, Game, State};
use balatro_engine::hand_eval::{evaluate_poker_hand, HandType, HAND_TYPES};
use balatro_engine::item_gen::Edition;
use balatro_engine::jokers::JokerKind;
use balatro_engine::preview::{PlayPreview, PreviewMode, Subset, N_SUBSETS, SUBSETS};
use std::collections::{BTreeMap, HashSet};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

fn implemented_joker_keys() -> Vec<&'static str> {
    content::JOKERS
        .iter()
        .map(|j| j.key)
        .filter(|k| JokerKind::from_key(k).is_some())
        .collect()
}

fn all_unlocked() -> HashSet<String> {
    let mut s = HashSet::new();
    for table in [
        content::JOKERS,
        content::TAROTS,
        content::PLANETS,
        content::SPECTRALS,
        content::VOUCHERS,
        content::BACKS,
    ] {
        for c in table {
            s.insert(c.key.to_string());
        }
    }
    s
}

/// Jokers whose own state grows during play (scaling), by key.
const SCALING: &[&str] = &[
    "j_green_joker",
    "j_ride_the_bus",
    "j_supernova",
    "j_ice_cream",
    "j_constellation",
    "j_hologram",
    "j_obelisk",
    "j_vampire",
    "j_lucky_cat",
    "j_flash",
    "j_red_card",
    "j_wee",
    "j_runner",
    "j_square",
    "j_castle",
    "j_popcorn",
    "j_campfire",
    "j_glass",
    "j_madness",
    "j_yorick",
    "j_rocket",
    "j_trousers",
    "j_hit_the_road",
    "j_ceremonial",
    "j_selzer",
    "j_spare_trousers",
    "j_canio",
    "j_ramen",
    "j_throwback",
    "j_loyalty_card",
    "j_card_sharp",
];

fn same_f64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn fmt_pos(p: &[usize]) -> String {
    format!("{p:?}")
}

/// Independent brute-force of the env's play-selection rules
/// (engine-py/src/core.rs masks() + check_subset).
fn env_valid(g: &Game, pos: &[usize]) -> bool {
    if g.state != State::SelectingHand || g.hand.is_empty() || g.blind.is_none() {
        return false;
    }
    let hand_n = g.hand.len();
    let forced: Vec<usize> = (0..hand_n).filter(|&i| g.hand[i].forced_selection).collect();
    let mut lo = 1i32.max(forced.len() as i32);
    let hi = 5.min(hand_n) as i32;
    if let Some(b) = g.blind.as_ref().and_then(|bl| bl.boss.as_ref()) {
        if !b.disabled {
            if let Some(n) = b.h_size_ge {
                if hand_n >= n {
                    lo = lo.max(n as i32);
                }
            }
        }
    }
    let lo = lo.min(hi);
    let n = pos.len() as i32;
    if n < lo || n > hi {
        return false;
    }
    let mut seen = vec![false; hand_n.max(8)];
    for &i in pos {
        if i >= hand_n || seen[i] {
            return false;
        }
        seen[i] = true;
    }
    forced.iter().all(|&i| seen[i])
}

fn independent_scoring_mask(g: &Game, pos: &[usize]) -> u32 {
    let ctx = g.eval_ctx();
    let cards: Vec<Card> = pos.iter().map(|&i| g.hand[i]).collect();
    let res = evaluate_poker_hand(&cards, ctx);
    let top = res.top.unwrap();
    let mut idx: Vec<usize> = if g.has_joker("j_splash") {
        (0..cards.len()).collect()
    } else {
        let mut v = res.groups(top)[0].clone();
        for (i, c) in cards.iter().enumerate() {
            if c.enhancement == Enhancement::Stone && !v.contains(&i) {
                v.push(i);
            }
        }
        v
    };
    idx.sort_unstable();
    let mut sorted_pos = pos.to_vec();
    sorted_pos.sort_unstable();
    idx.iter().fold(0u32, |m, &i| m | (1 << sorted_pos[i]))
}

#[derive(Default)]
struct Coverage {
    states: u64,
    plays_checked_exact: u64,
    plays_checked_luckfree_p: u64,
    luck_dependent: u64,
    pre_scoring_random: u64,
    joker_count: [u64; 8],
    with_scaling_joker: u64,
    with_copy_joker: u64,
    with_retrigger_joker: u64,
    plasma: u64,
    decks: [u64; 15],
    stake1: u64,
    stake8: u64,
    bosses: BTreeMap<&'static str, u64>,
    debuffed_hands: u64,
    ox_fired: u64,
    played_stone: u64,
    played_glass: u64,
    played_lucky: u64,
    held_steel: u64,
    played_face_down: u64,
    clears_blind: u64,
    hand_types: [u64; 12],
    subset_batches: u64,
    subsets_valid: u64,
    subsets_invalid: u64,
    forced_selection_states: u64,
    oops_states: u64,
    unchanged_scaling_state_changed: u64,
    luck_changed_score: u64,
    /// States by hand size: [9 cards, 10 cards, 11+ cards].
    big_hand: [u64; 3],
    /// Exact-vs-real plays whose subset names slot 8 or 9 (the rows added by
    /// the 10-slot window).
    window_rows_checked: u64,
    /// ... of which under a boss that debuffs / flips cards.
    window_rows_checked_flip_debuff: u64,
}

struct Driver<'a> {
    rng: Rng,
    cov: &'a mut Coverage,
    joker_keys: Vec<&'static str>,
    full_sweep_every: u64,
    /// Hand size the deck starts with (the scenario draws bigger hands).
    base_hand: Option<usize>,
    /// A challenge run (Rich get Richer, Double or Nothing, X-ray Vision): the money is drawn from a table of
    /// interesting amounts (negative, 0, 1, a few dollars, hundreds) at every blind select, so the dollar cap of
    /// `chips_dollar_cap` bites at every size, with The Tooth and The Ox forced in rotation.
    challenge_money: bool,
}

fn boss_keys() -> Vec<&'static str> {
    content::BLINDS.iter().filter(|b| b.boss).map(|b| b.key).collect()
}

impl<'a> Driver<'a> {
    fn random_edition(&mut self) -> Option<Edition> {
        match self.rng.below(8) {
            0 => Some(Edition::Foil),
            1 => Some(Edition::Holo),
            2 => Some(Edition::Polychrome),
            3 => Some(Edition::Negative),
            _ => None,
        }
    }

    fn scramble_deck(&mut self, g: &mut Game) {
        let p = [0.0, 0.05, 0.15, 0.35][self.rng.below(4)];
        for c in g.deck.cards.iter_mut() {
            if !self.rng.chance(p) {
                continue;
            }
            c.enhancement = match self.rng.below(8) {
                0 => Enhancement::Bonus,
                1 => Enhancement::Mult,
                2 => Enhancement::Wild,
                3 => Enhancement::Glass,
                4 => Enhancement::Steel,
                5 => Enhancement::Stone,
                6 => Enhancement::Gold,
                _ => Enhancement::Lucky,
            };
            if self.rng.chance(0.2) {
                c.edition = Some(match self.rng.below(3) {
                    0 => CardEdition::Foil,
                    1 => CardEdition::Holo,
                    _ => CardEdition::Polychrome,
                });
            }
            if self.rng.chance(0.15) {
                c.seal = Some(match self.rng.below(4) {
                    0 => Seal::Gold,
                    1 => Seal::Red,
                    2 => Seal::Blue,
                    _ => Seal::Purple,
                });
            }
            if self.rng.chance(0.05) {
                c.perma_bonus = (self.rng.below(5) * 10) as f64;
            }
        }
    }

    /// Collapse part of the deck onto one rank / suit so Five of a Kind,
    /// Flush Five, Flush House, Straight Flush... actually occur.
    fn homogenize_deck(&mut self, g: &mut Game) {
        let rank = 2 + self.rng.below(13) as i32;
        let suit = g.deck.cards[0].suit;
        let mode = self.rng.below(3);
        for c in g.deck.cards.iter_mut() {
            if !self.rng.chance(0.55) {
                continue;
            }
            match mode {
                0 => {
                    c.id = rank;
                    c.suit = suit;
                }
                1 => c.id = rank,
                _ => c.suit = suit,
            }
        }
    }

    fn inject_jokers(&mut self, g: &mut Game) {
        // Mostly 0-5 extra jokers; bias toward 3-5.
        let want = match self.rng.below(10) {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            4 | 5 => 3,
            6 | 7 => 4,
            _ => 5,
        };
        while g.jokers.len() < want {
            let key = if self.rng.chance(0.35) {
                SCALING_OR_COPY[self.rng.below(SCALING_OR_COPY.len())]
            } else {
                self.joker_keys[self.rng.below(self.joker_keys.len())]
            };
            if JokerKind::from_key(key).is_none() {
                continue;
            }
            let ed = self.random_edition();
            g.debug_add_joker(key, ed);
        }
        // Occasionally debuff one (perishable / boss debuff) and perturb
        // joker ability state (a mid-run scaled joker).
        for j in g.jokers.iter_mut() {
            if self.rng.chance(0.06) {
                j.debuff = true;
            }
            if self.rng.chance(0.15) {
                j.mult += self.rng.below(12) as f64;
            }
            if self.rng.chance(0.12) {
                j.x_mult += self.rng.below(6) as f64 * 0.25;
            }
            if self.rng.chance(0.12) {
                j.chips += self.rng.below(60) as f64;
            }
        }
    }

    fn scenario_setup(&mut self, g: &mut Game) {
        // Hands of 9 / 10 / 11+ cards (Paint Brush, Palette, Juggler, Troubadour,
        // Juggle Tag, Painted Deck): the window rows over slots 8 and 9 must be
        // exact like every other row.
        let base = *self.base_hand.get_or_insert(g.hand_size as usize);
        g.hand_size = if self.rng.chance(0.45) { (base + 1 + self.rng.below(3)) as i64 } else { base as i64 };
        if self.rng.chance(0.7) {
            self.inject_jokers(g);
        }
        if self.rng.chance(0.6) {
            self.scramble_deck(g);
        }
        if self.rng.chance(0.12) {
            self.homogenize_deck(g);
        }
        if self.rng.chance(0.25) {
            // Level up some hands.
            for _ in 0..3 {
                let h = HAND_TYPES[self.rng.below(12)];
                g.levels.level_up(h, self.rng.below(6) as i32);
            }
        }
        // Re-roll the probability multiplier each blind: mostly normal odds,
        // sometimes Oops!-style doubling / quadrupling (events with p >= 1
        // become certain, which the luck-free preview must still apply).
        g.prob_normal = match self.rng.below(20) {
            0 | 1 | 2 => 2.0,
            3 => 4.0,
            _ => 1.0,
        };
        if self.challenge_money {
            const MONEY: [f64; 14] = [-9.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 40.0, 75.0, 100.0, 400.0];
            g.dollars = MONEY[self.rng.below(MONEY.len())];
        } else if self.rng.chance(0.3) {
            g.dollars += self.rng.below(60) as f64;
        }
        if self.rng.chance(0.2) {
            // Make some hand types look "most played" (The Ox).
            g.most_played = HAND_TYPES[self.rng.below(12)];
        }
    }

    fn random_valid_subset(&mut self, g: &Game) -> Vec<usize> {
        // Rejection-sample a selectable play.
        let n = g.hand.len();
        for _ in 0..400 {
            let k = 1 + self.rng.below(5.min(n));
            let mut pos: Vec<usize> = Vec::new();
            while pos.len() < k {
                let i = self.rng.below(n);
                if !pos.contains(&i) {
                    pos.push(i);
                }
            }
            pos.sort_unstable();
            if env_valid(g, &pos) {
                return pos;
            }
        }
        // Fall back: forced cards + fill to bounds.
        let mut pos: Vec<usize> = (0..n).filter(|&i| g.hand[i].forced_selection).collect();
        let mut i = 0;
        while pos.len() < 5.min(n) {
            if !pos.contains(&i) {
                pos.push(i);
            }
            i += 1;
        }
        pos.sort_unstable();
        pos
    }

    fn check_state(&mut self, g: &mut Game, stake: u8, deck: u8) -> Vec<usize> {
        let before_debug = format!("{g:?}");
        let before_digest = g.rng.digest();
        let hand_n = g.hand.len();

        // Coverage bookkeeping for the state.
        {
            let c = &mut *self.cov;
            c.states += 1;
            c.joker_count[g.jokers.len().min(7)] += 1;
            c.decks[deck as usize] += 1;
            if stake == 1 {
                c.stake1 += 1;
            }
            if stake == 8 {
                c.stake8 += 1;
            }
            if deck == 13 {
                c.plasma += 1;
            }
            if g.jokers.iter().any(|j| SCALING.contains(&j.kind.key())) {
                c.with_scaling_joker += 1;
            }
            if g.jokers.iter().any(|j| matches!(j.kind.key(), "j_blueprint" | "j_brainstorm")) {
                c.with_copy_joker += 1;
            }
            if g
                .jokers
                .iter()
                .any(|j| matches!(j.kind.key(), "j_hack" | "j_sock_and_buskin" | "j_mime" | "j_dusk" | "j_selzer" | "j_hanging_chad"))
            {
                c.with_retrigger_joker += 1;
            }
            if let Some(b) = g.blind.as_ref().and_then(|b| b.boss.as_ref()) {
                *c.bosses.entry(b.name).or_insert(0) += 1;
            }
            if g.hand.iter().any(|c| c.forced_selection) {
                c.forced_selection_states += 1;
            }
            if g.prob_normal > 1.0 {
                c.oops_states += 1;
            }
            match g.hand.len() {
                9 => c.big_hand[0] += 1,
                10 => c.big_hand[1] += 1,
                n if n > 10 => c.big_hand[2] += 1,
                _ => {}
            }
        }

        // ---- batch vs single, validity vs brute force ----
        let batch = g.preview_subsets();
        assert_eq!(batch.len(), N_SUBSETS);
        self.cov.subset_batches += 1;
        for (row, sub) in batch.iter().zip(SUBSETS.iter()) {
            let pos = sub.to_vec();
            let valid = env_valid(g, &pos);
            assert_eq!(row.valid, valid, "validity of {} (hand {hand_n})", fmt_pos(&pos));
            if valid {
                self.cov.subsets_valid += 1;
            } else {
                self.cov.subsets_invalid += 1;
            }
        }

        // ---- choose which subsets get the heavy exact-vs-real check ----
        let full_sweep = self.cov.states % self.full_sweep_every == 0;
        let mut chosen: Vec<usize> = Vec::new(); // indices into SUBSETS
        if full_sweep {
            chosen.extend(0..N_SUBSETS);
        } else {
            for _ in 0..4 {
                chosen.push(self.rng.below(N_SUBSETS));
            }
            // The table is 637 rows long: uniform picks mostly land on rows a
            // small hand cannot reach, so also draw from the valid rows.
            let valid_rows: Vec<usize> =
                batch.iter().enumerate().filter(|(_, p)| p.valid).map(|(i, _)| i).collect();
            for _ in 0..4 {
                if !valid_rows.is_empty() {
                    chosen.push(valid_rows[self.rng.below(valid_rows.len())]);
                }
            }
            // ... and, on hands that reach the window rows, specifically those.
            let window_rows: Vec<usize> = valid_rows.iter().copied().filter(|&i| i >= 218).collect();
            for _ in 0..4 {
                if !window_rows.is_empty() {
                    chosen.push(window_rows[self.rng.below(window_rows.len())]);
                }
            }
        }
        // Rare hand types are under-sampled by uniform picks: add a few.
        {
            let mut rare: Vec<usize> = batch
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.valid && !matches!(p.hand, HandType::HighCard | HandType::Pair)
                })
                .map(|(i, _)| i)
                .collect();
            for _ in 0..3 {
                if rare.is_empty() {
                    break;
                }
                let k = self.rng.below(rare.len());
                chosen.push(rare.swap_remove(k));
            }
        }
        // Always include the best-by-preview valid subset (the likely play).
        if let Some((bi, _)) = batch
            .iter()
            .enumerate()
            .filter(|(_, p)| p.valid)
            .max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap())
        {
            chosen.push(bi);
        }

        for ci in chosen {
            let sub = SUBSETS[ci];
            let pos = sub.to_vec();
            let row = batch[ci];
            if !row.valid {
                // Invalid rows are all-default.
                assert_eq!(row, PlayPreview::default());
                continue;
            }
            // Single luck-free equals the batch row.
            let lf = g.preview_play(&pos, PreviewMode::LuckFree);
            assert_eq!(lf, row, "batch row != single luck-free for {}", fmt_pos(&pos));

            // Exact preview vs the REAL play on a clone.
            let ex = g.preview_play(&pos, PreviewMode::Exact);
            if ci >= 218 {
                self.cov.window_rows_checked += 1;
                if let Some(b) = g.blind.as_ref().and_then(|b| b.boss.as_ref()) {
                    if matches!(
                        b.name,
                        "The Club" | "The Goad" | "The Window" | "The Head" | "The Plant"
                            | "The Pillar" | "Verdant Leaf" | "The Wheel" | "The House"
                            | "The Mark" | "The Fish" | "Crimson Heart" | "Amber Acorn"
                            | "The Hook" | "The Tooth" | "The Psychic" | "Cerulean Bell"
                    ) {
                        self.cov.window_rows_checked_flip_debuff += 1;
                    }
                }
            }
            let mut real_game = g.clone();
            let blind_chips = real_game.blind.as_ref().unwrap().chips;
            let real = real_game.play(pos.clone());
            let ctx = format!(
                "state#{} deck {deck} stake {stake} pos {} hand {} jokers [{}] boss {:?}",
                self.cov.states,
                fmt_pos(&pos),
                real.hand.name(),
                g.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>().join(","),
                g.blind.as_ref().and_then(|b| b.boss.as_ref()).map(|b| b.name),
            );
            assert!(ex.valid, "{ctx}");
            assert_eq!(ex.hand, real.hand, "{ctx}: hand");
            assert!(same_f64(ex.chips, real.chips), "{ctx}: chips {} vs {}", ex.chips, real.chips);
            assert!(same_f64(ex.mult, real.mult), "{ctx}: mult {} vs {}", ex.mult, real.mult);
            assert!(same_f64(ex.score, real.score), "{ctx}: score {} vs {}", ex.score, real.score);
            assert!(
                same_f64(ex.dollars, real.dollars),
                "{ctx}: dollars {} vs {}",
                ex.dollars,
                real.dollars
            );
            assert_eq!(ex.debuffed_hand, real.debuffed_hand, "{ctx}: debuffed");
            assert_eq!(ex.ox_zeroes_dollars, real.ox_triggered, "{ctx}: ox");
            assert_eq!(
                ex.clears_blind,
                real_game.chips >= blind_chips,
                "{ctx}: clears_blind (chips {} blind {blind_chips})",
                real_game.chips
            );
            self.cov.plays_checked_exact += 1;

            // Always-equal fields between luck-free and exact.
            assert_eq!(lf.hand, ex.hand, "{ctx}: lf hand");
            assert_eq!(lf.debuffed_hand, ex.debuffed_hand, "{ctx}: lf debuffed");
            assert_eq!(lf.scoring_mask, ex.scoring_mask, "{ctx}: scoring mask lf/exact");
            assert_eq!(
                lf.scoring_mask,
                independent_scoring_mask(g, &pos),
                "{ctx}: scoring mask vs independent"
            );
            assert_eq!(lf.tooth_cost, ex.tooth_cost, "{ctx}: tooth");
            assert_eq!(lf.played_face_down, ex.played_face_down, "{ctx}: pfd");
            assert_eq!(lf.held_face_down, ex.held_face_down, "{ctx}: hfd");
            assert_eq!(lf.pre_scoring_random, ex.pre_scoring_random, "{ctx}: pre_scoring_random");
            // With a random pre-scoring discard (The Hook) the held cards
            // differ between the luck-free and the real pass, so draws
            // (e.g. Reserved Parking on held face cards) can differ too.
            if !ex.pre_scoring_random {
                assert_eq!(
                    lf.luck_dependent, ex.luck_dependent,
                    "{ctx}: luck_dependent (luck-free asked for a draw <=> exact pass drew)"
                );
            }
            assert_eq!(lf.ox_zeroes_dollars, ex.ox_zeroes_dollars, "{ctx}: lf ox");

            // The predicate P: luck-free is bit-equal to the real play.
            if !ex.luck_dependent && !ex.pre_scoring_random {
                assert!(!lf.luck_dependent, "{ctx}: P holds but luck-free asked for a draw");
                assert!(same_f64(lf.chips, real.chips), "{ctx}: P chips {} vs {}", lf.chips, real.chips);
                assert!(same_f64(lf.mult, real.mult), "{ctx}: P mult {} vs {}", lf.mult, real.mult);
                assert!(same_f64(lf.score, real.score), "{ctx}: P score {} vs {}", lf.score, real.score);
                assert!(same_f64(lf.dollars, real.dollars), "{ctx}: P dollars");
                assert_eq!(lf.clears_blind, ex.clears_blind, "{ctx}: P clears");
                self.cov.plays_checked_luckfree_p += 1;
            }
            if ex.luck_dependent {
                self.cov.luck_dependent += 1;
                if !same_f64(lf.score, ex.score) || !same_f64(lf.dollars, ex.dollars) {
                    self.cov.luck_changed_score += 1;
                }
            }
            if ex.pre_scoring_random {
                self.cov.pre_scoring_random += 1;
            }
            if ex.debuffed_hand {
                self.cov.debuffed_hands += 1;
            }
            if ex.ox_zeroes_dollars {
                self.cov.ox_fired += 1;
            }
            if ex.played_face_down {
                self.cov.played_face_down += 1;
            }
            if ex.clears_blind {
                self.cov.clears_blind += 1;
            }
            self.cov.hand_types[ex.hand.index()] += 1;
            let played: Vec<&Card> = pos.iter().map(|&i| &g.hand[i]).collect();
            if played.iter().any(|c| c.enhancement == Enhancement::Stone) {
                self.cov.played_stone += 1;
            }
            if played.iter().any(|c| c.enhancement == Enhancement::Glass) {
                self.cov.played_glass += 1;
            }
            if played.iter().any(|c| c.enhancement == Enhancement::Lucky) {
                self.cov.played_lucky += 1;
            }
            if g.hand
                .iter()
                .enumerate()
                .any(|(i, c)| c.enhancement == Enhancement::Steel && !pos.contains(&i))
            {
                self.cov.held_steel += 1;
            }
        }

        // ---- nothing was mutated ----
        let after_debug = format!("{g:?}");
        assert_eq!(before_debug, after_debug, "preview mutated the Game");
        assert_eq!(before_digest, g.rng.digest(), "preview moved an RNG stream");

        // ---- pick the action: sometimes the best preview, sometimes random ----
        if self.rng.chance(0.6) {
            if let Some((bi, _)) = batch
                .iter()
                .enumerate()
                .filter(|(_, p)| p.valid)
                .max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap())
            {
                return SUBSETS[bi].to_vec();
            }
        }
        self.random_valid_subset(g)
    }
}

/// Jokers worth over-sampling: scaling, copy, retrigger and RNG jokers.
const SCALING_OR_COPY: &[&str] = &[
    "j_blueprint",
    "j_brainstorm",
    "j_hack",
    "j_sock_and_buskin",
    "j_mime",
    "j_dusk",
    "j_selzer",
    "j_hanging_chad",
    "j_green_joker",
    "j_ride_the_bus",
    "j_supernova",
    "j_constellation",
    "j_hologram",
    "j_obelisk",
    "j_vampire",
    "j_lucky_cat",
    "j_flash",
    "j_wee",
    "j_runner",
    "j_square",
    "j_castle",
    "j_hiker",
    "j_dna",
    "j_baron",
    "j_misprint",
    "j_bloodstone",
    "j_business",
    "j_space",
    "j_8_ball",
    "j_oops",
    "j_four_fingers",
    "j_shortcut",
    "j_smeared",
    "j_splash",
    "j_pareidolia",
    "j_midas_mask",
    "j_photograph",
    "j_steel_joker",
    "j_glass",
    "j_raised_fist",
    "j_blackboard",
    "j_swashbuckler",
    "j_bull",
    "j_bootstraps",
    "j_acrobat",
    "j_card_sharp",
    "j_loyalty_card",
    "j_ancient",
    "j_idol",
    "j_triboulet",
    "j_shoot_the_moon",
    "j_ice_cream",
    "j_popcorn",
    "j_campfire",
    "j_throwback",
    "j_stencil",
    "j_cavendish",
];

fn run_one(i: u64, cov: &mut Coverage, full_sweep_every: u64) {
    run_one_in(i, cov, full_sweep_every, None);
}

/// One scripted run; `challenge` starts a real challenge (stake 1, the Challenge Deck) instead of a plain run.
fn run_one_in(
    i: u64,
    cov: &mut Coverage,
    full_sweep_every: u64,
    challenge: Option<&'static balatro_engine::challenge::ChallengeDef>,
) {
    let seed = format!("PRV{i:05}");
    let deck = if challenge.is_some() { 0 } else { (i % 15) as u8 }; // (coverage index only for a challenge)
    let stake: u8 = if challenge.is_none() && (i / 15) % 2 != 0 { 8 } else { 1 };
    let bosses = boss_keys();
    let mut d = Driver {
        rng: Rng(0x9E37_79B9_7F4A_7C15 ^ (i + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)),
        cov,
        joker_keys: implemented_joker_keys(),
        full_sweep_every,
        base_hand: None,
        challenge_money: challenge.is_some(),
    };
    let mut g = match challenge {
        Some(def) => Game::new_run_challenge_cfg(def, &seed, None, all_unlocked(), HashSet::new(), 1),
        None => Game::new_run_deck_staked(&seed, None, all_unlocked(), stake, deck),
    };
    let mut safety = 0;
    let mut boss_rot = (i as usize * 7) % bosses.len();
    loop {
        safety += 1;
        if safety > 400 {
            break;
        }
        if g.state != State::SelectingHand {
            // Outside hand selection nothing is playable: every row invalid.
            let rows = g.preview_subsets();
            assert_eq!(rows.len(), N_SUBSETS);
            assert!(rows.iter().all(|r| *r == PlayPreview::default()));
            assert_eq!(g.preview_play(&[0], PreviewMode::LuckFree), PlayPreview::default());
            assert_eq!(g.preview_play(&[0], PreviewMode::Exact), PlayPreview::default());
        }
        match g.state {
            State::BlindSelect => {
                d.scenario_setup(&mut g);
                // Force a boss from the rotation for Boss blinds (and
                // sometimes for the ante's boss ahead of time).
                if g.blind_on_deck == BlindKind::Boss || d.rng.chance(0.2) {
                    g.boss = bosses[boss_rot % bosses.len()].to_string();
                    boss_rot += 1;
                }
                g.select_blind();
            }
            State::SelectingHand => {
                if g.hand.is_empty() {
                    break;
                }
                // Pre-play: occasionally set up Oops / extra levels mid-round.
                let play_pos = d.check_state(&mut g, stake, deck);
                // Real action. Discard ~20% of the time when allowed.
                if g.discards_left > 0 && d.rng.chance(0.2) && g.hand.len() >= 2 {
                    let k = 1 + d.rng.below(3.min(g.hand.len()));
                    let mut pos: Vec<usize> = Vec::new();
                    while pos.len() < k {
                        let i = d.rng.below(g.hand.len());
                        if !pos.contains(&i) {
                            pos.push(i);
                        }
                    }
                    // Forced (Cerulean Bell) cards must be in a discard too.
                    for (i, c) in g.hand.iter().enumerate() {
                        if c.forced_selection && !pos.contains(&i) {
                            pos.push(i);
                        }
                    }
                    pos.truncate(5);
                    pos.sort_unstable();
                    g.discard(pos);
                } else {
                    // Property 4b: the play simulated on a clone BEFORE the
                    // previews ran equals the real play (previews are
                    // side-effect free on the stream the play consumes).
                    let mut sim = g.clone();
                    let sim_res = sim.play(play_pos.clone());
                    let real = g.play(play_pos.clone());
                    assert!(same_f64(sim_res.score, real.score));
                    assert!(same_f64(sim_res.mult, real.mult));
                    assert!(same_f64(sim_res.chips, real.chips));
                    assert!(same_f64(sim_res.dollars, real.dollars));
                    assert_eq!(sim.rng.digest(), g.rng.digest());
                }
            }
            State::RoundEval => g.cash_out(),
            State::Shop => {
                // Buy a few jokers (money permitting), then leave.
                if d.rng.chance(0.7) {
                    let n = g.shop.as_ref().map_or(0, |s| s.jokers.len());
                    for k in 0..n {
                        if d.rng.chance(0.6) {
                            let _ = g.buy_joker(k.min(g.shop.as_ref().map_or(0, |s| s.jokers.len()).saturating_sub(1)));
                        }
                    }
                }
                g.end_shop();
            }
            State::PackOpen => g.pack_skip(),
            State::GameOver => break,
        }
    }
}

#[test]
fn preview_matches_real_play() {
    let n_runs: u64 = std::env::var("PREVIEW_PARITY_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let sweep: u64 = std::env::var("PREVIEW_PARITY_SWEEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(25);
    let mut cov = Coverage::default();
    for i in 0..n_runs {
        run_one(i, &mut cov, sweep);
    }
    // ---- coverage report ----
    eprintln!("== preview parity coverage ==");
    eprintln!("runs {n_runs}, hand-selection states {}", cov.states);
    eprintln!(
        "plays checked: exact==real {}, luck-free==real under P {}, luck_dependent {} (of which luck-free differs from the real score/dollars: {}), pre_scoring_random {}",
        cov.plays_checked_exact,
        cov.plays_checked_luckfree_p,
        cov.luck_dependent,
        cov.luck_changed_score,
        cov.pre_scoring_random
    );
    eprintln!(
        "subset batches {} ({} valid / {} invalid rows)",
        cov.subset_batches, cov.subsets_valid, cov.subsets_invalid
    );
    eprintln!("states by #jokers (0..7+): {:?}", cov.joker_count);
    eprintln!(
        "scaling-joker states {}, copy (Blueprint/Brainstorm) {}, retrigger {}, Plasma {}, stake1 {}, stake8 {}, forced-selection {}, Oops {}",
        cov.with_scaling_joker,
        cov.with_copy_joker,
        cov.with_retrigger_joker,
        cov.plasma,
        cov.stake1,
        cov.stake8,
        cov.forced_selection_states,
        cov.oops_states
    );
    eprintln!(
        "hand 9 / 10 / 11+ states {:?}; window-row (slot 8/9) exact-vs-real plays {} (under flip/debuff bosses {})",
        cov.big_hand, cov.window_rows_checked, cov.window_rows_checked_flip_debuff
    );
    eprintln!("states by deck: {:?}", cov.decks);
    eprintln!("states by boss: {:?}", cov.bosses);
    eprintln!(
        "checked plays: debuffed {}, Ox {}, Stone {}, Glass {}, Lucky {}, held Steel {}, face-down played {}, clears blind {}",
        cov.debuffed_hands,
        cov.ox_fired,
        cov.played_stone,
        cov.played_glass,
        cov.played_lucky,
        cov.held_steel,
        cov.played_face_down,
        cov.clears_blind
    );
    eprintln!("checked plays by hand type:");
    for h in HAND_TYPES {
        eprintln!("  {:16} {}", h.name(), cov.hand_types[h.index()]);
    }

    // ---- coverage floors (only meaningful at the default size) ----
    if n_runs >= 300 {
        assert!(cov.states >= 4000, "states {}", cov.states);
        assert!(cov.joker_count[3] + cov.joker_count[4] + cov.joker_count[5] >= 1500);
        assert!(cov.with_scaling_joker >= 1000);
        assert!(cov.with_copy_joker >= 300);
        assert!(cov.with_retrigger_joker >= 300);
        assert!(cov.plasma >= 200);
        assert!(cov.stake1 >= 1000 && cov.stake8 >= 1000);
        for b in [
            "The Eye", "The Mouth", "The Psychic", "The Arm", "The Ox", "The Flint", "The Plant",
            "The Hook", "The Tooth", "The Club", "The Head", "Cerulean Bell",
        ] {
            assert!(cov.bosses.get(b).copied().unwrap_or(0) >= 20, "boss {b}: {:?}", cov.bosses.get(b));
        }
        assert!(cov.played_stone >= 100);
        assert!(cov.played_glass >= 100);
        assert!(cov.played_lucky >= 100);
        assert!(cov.held_steel >= 100);
        assert!(cov.plays_checked_luckfree_p >= 2000);
        assert!(cov.luck_dependent >= 200);
        assert!(cov.debuffed_hands >= 50);
        assert!(cov.forced_selection_states >= 5);
        // The 10-slot window: hands of 9 / 10 / 11+ cards and the rows over
        // slots 8 and 9 compared against real plays.
        assert!(cov.big_hand[0] >= 300, "9-card states {:?}", cov.big_hand);
        assert!(cov.big_hand[1] >= 300, "10-card states {:?}", cov.big_hand);
        assert!(cov.big_hand[2] >= 300, "11+ card states {:?}", cov.big_hand);
        assert!(cov.window_rows_checked >= 3000, "window rows {}", cov.window_rows_checked);
        assert!(
            cov.window_rows_checked_flip_debuff >= 500,
            "window rows under flip / debuff bosses {}",
            cov.window_rows_checked_flip_debuff
        );
    }
    // Unused-field guards.
    let _ = (Subset::from_positions(&[0]), HandType::HighCard, BlindKind::Small);
    let _ = cov.unchanged_scaling_state_changed;
}

/// The same proof in the challenge states the rules change: Rich get Richer (`chips_dollar_cap`: the cap of every chip
/// write, with the money drawn from negative to hundreds and The Tooth / The Ox forced in rotation), Double or Nothing
/// (the `perma_debuff` marks of earlier hands on the cards of this one) and X-ray Vision (face-down hand cards). At every
/// hand-selection state of every run the exact preview is bit-equal to a real play, the luck-free preview too wherever no
/// PRNG draw was needed, and the batch rows equal the single previews (all asserted by `check_state`).
#[test]
fn preview_matches_real_play_in_challenge_states() {
    let n_runs: u64 = std::env::var("PREVIEW_PARITY_RUNS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|n| (n / 3).max(24))
        .unwrap_or(120);
    let mut cov = Coverage::default();
    let ids = ["c_rich_1", "c_double_nothing_1", "c_xray_1"];
    let mut capped_checked = 0u64;
    for i in 0..n_runs {
        let def = balatro_engine::challenge::challenge_by_id(ids[(i % 3) as usize]).unwrap();
        run_one_in(1000 + i, &mut cov, 25, Some(def));
        if def.id == "c_rich_1" {
            capped_checked += 1;
        }
    }
    eprintln!(
        "challenge preview parity: {} runs, {} states, exact==real plays {}, luck-free==real under P {}, debuffed hands {}, Ox {}, face-down played {}",
        n_runs, cov.states, cov.plays_checked_exact, cov.plays_checked_luckfree_p, cov.debuffed_hands, cov.ox_fired, cov.played_face_down
    );
    assert!(capped_checked >= 8);
    assert!(cov.states >= 400, "states {}", cov.states);
    assert!(cov.plays_checked_exact >= 1500);
    assert!(cov.bosses.get("The Tooth").copied().unwrap_or(0) >= 5, "Tooth {:?}", cov.bosses.get("The Tooth"));
    assert!(cov.bosses.get("The Ox").copied().unwrap_or(0) >= 5, "Ox {:?}", cov.bosses.get("The Ox"));
    assert!(cov.played_face_down >= 20, "face-down played {}", cov.played_face_down);
}

/// The dollar cap is real: the same hand scores less, as the cap says, at every amount of money (the exact preview,
/// the luck-free one and a real play agree, and the chips never exceed `max(dollars, 0)` + what The Flint halves).
#[test]
fn rich_get_richer_caps_the_chips_at_the_dollars() {
    let def = balatro_engine::challenge::challenge_by_id("c_rich_1").unwrap();
    for (k, money) in [-5.0f64, 0.0, 1.0, 7.0, 25.0, 100.0, 5000.0].into_iter().enumerate() {
        let mut g = Game::new_run_challenge_cfg(def, &format!("RCAP{k:04}"), None, all_unlocked(), HashSet::new(), 1);
        g.select_blind();
        g.dollars = money;
        let pos: Vec<usize> = (0..5.min(g.hand.len())).collect();
        let ex = g.preview_play(&pos, PreviewMode::Exact);
        let lf = g.preview_play(&pos, PreviewMode::LuckFree);
        let mut c = g.clone();
        let real = c.play(pos.clone());
        assert!(same_f64(ex.score, real.score) && same_f64(ex.chips, real.chips), "{money}: exact {ex:?} real chips {} score {}", real.chips, real.score);
        assert!(same_f64(lf.chips, real.chips) && same_f64(lf.score, real.score), "{money}: luck-free {lf:?}");
        assert!(real.chips <= money.max(0.0), "{money}: chips {} exceed the cap", real.chips);
    }
}

/// Hands larger than 8 cards (Juggler / Troubadour / Juggle Tag): the
/// arbitrary-subset entry point previews slots beyond the static table, and
/// matches the real play (exact mode) / luck-free rules like everything else.
#[test]
fn arbitrary_subsets_on_large_hands() {
    let mut checked = 0u64;
    for i in 0..60u64 {
        let seed = format!("BIG{i:04}");
        let mut g = Game::new_run_deck_staked(&seed, None, all_unlocked(), 1, (i % 15) as u8);
        let mut d_rng = Rng(0x1234_5678_9ABC_DEF1 ^ (i + 1));
        g.debug_add_joker("j_blueprint", None);
        g.debug_add_joker("j_baron", None);
        g.debug_add_joker("j_hiker", None);
        g.select_blind();
        for front in ["S_K", "D_7", "C_Q", "H_A", "S_T"] {
            g.debug_add_hand_card(front, Enhancement::None, None);
        }
        assert!(g.hand.len() >= 12, "hand {}", g.hand.len());
        let n = g.hand.len();
        // Random subsets over the WHOLE hand (slots up to n-1).
        let mut subs: Vec<Subset> = Vec::new();
        for _ in 0..40 {
            let k = 1 + d_rng.below(5);
            let mut pos: Vec<usize> = Vec::new();
            while pos.len() < k {
                let s = d_rng.below(n);
                if !pos.contains(&s) {
                    pos.push(s);
                }
            }
            subs.push(Subset::from_positions(&pos).unwrap());
        }
        // A duplicate pair is not a subset at all; an out-of-range slot is
        // a subset the environment would not allow.
        assert!(Subset::from_positions(&[3, 3]).is_none());
        subs.push(Subset::from_positions(&[n, 0]).unwrap());
        let mut rows = Vec::new();
        g.preview_subset_list(&subs, &mut rows);
        assert_eq!(rows.len(), subs.len());
        for (sub, row) in subs.iter().zip(&rows) {
            let pos = sub.to_vec();
            assert_eq!(row.valid, env_valid(&g, &pos), "validity {pos:?}");
            if !row.valid {
                continue;
            }
            let ex = g.preview_play(&pos, PreviewMode::Exact);
            let mut c = g.clone();
            let real = c.play(pos.clone());
            assert!(same_f64(ex.score, real.score) && same_f64(ex.chips, real.chips));
            assert!(same_f64(ex.mult, real.mult) && same_f64(ex.dollars, real.dollars));
            assert_eq!(ex.hand, real.hand);
            if !ex.luck_dependent && !ex.pre_scoring_random {
                assert!(same_f64(row.score, real.score), "{pos:?}: {} vs {}", row.score, real.score);
                assert!(same_f64(row.dollars, real.dollars));
            }
            checked += 1;
        }
    }
    assert!(checked > 1500, "checked {checked}");
}
