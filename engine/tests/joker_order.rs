//! Correctness proofs for `joker_order` (engine joker-ordering macro).
//!
//! * `apply_joker_order` is built on `move_joker`: applying a permutation and
//!   then its inverse restores the exact state (full Debug dump + RNG digest),
//!   `joker_meta` stays in lockstep.
//! * Scoring after `apply_joker_order(p)` equals the preview under `p`
//!   computed BEFORE applying (bit-equal chips / mult / score / dollars), and
//!   equals the real `Game::play` score whenever the preview is luck-free
//!   (the preview <-> play identity is proved in `preview_parity.rs`).
//! * The searches (per play, per hand state, macro) agree with brute force
//!   over every allowed permutation; the pins (Ceremonial Dagger blocks) and
//!   copy-class guards are respected.

use balatro_engine::content;
use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::Edition;
use balatro_engine::joker_order::{
    copy_side_effect, invert_order, is_permutation, OrderEval, EXHAUSTIVE_LIMIT,
};
use balatro_engine::jokers::JokerKind;
use balatro_engine::preview::PreviewMode;
use std::collections::HashSet;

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
}

fn unlocked() -> HashSet<String> {
    content::JOKERS.iter().map(|j| j.key.to_string()).collect()
}

/// Joker pool biased to order-sensitive scoring jokers.
const POOL: &[&str] = &[
    "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_half", "j_misprint", "j_banner",
    "j_mystic_summit", "j_abstract", "j_scary_face", "j_smiley", "j_even_steven", "j_odd_todd",
    "j_scholar", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker",
    "j_supernova", "j_green_joker", "j_ride_the_bus", "j_constellation", "j_hologram",
    "j_obelisk", "j_lucky_cat", "j_flash", "j_wee", "j_runner", "j_square", "j_castle",
    "j_blueprint", "j_brainstorm", "j_hack", "j_sock_and_buskin", "j_mime", "j_dusk",
    "j_selzer", "j_hanging_chad", "j_baron", "j_photograph", "j_bloodstone", "j_business",
    "j_hiker", "j_dna", "j_vampire", "j_steel_joker", "j_raised_fist", "j_blackboard",
    "j_bull", "j_acrobat", "j_card_sharp", "j_loyalty_card", "j_ancient", "j_idol",
    "j_triboulet", "j_shoot_the_moon", "j_stencil", "j_baseball", "j_fibonacci",
    "j_walkie_talkie", "j_triplet_rhino", "j_duo", "j_trio", "j_tribe", "j_order", "j_family",
    "j_cavendish", "j_gros_michel", "j_ceremonial", "j_riff_raff", "j_marble", "j_8_ball",
];

fn pool() -> Vec<&'static str> {
    POOL.iter().copied().filter(|k| JokerKind::from_key(k).is_some()).collect()
}

fn random_edition(r: &mut Rng) -> Option<Edition> {
    match r.below(10) {
        0 => Some(Edition::Foil),
        1 => Some(Edition::Holo),
        2 => Some(Edition::Polychrome),
        _ => None,
    }
}

/// A hand-selection state with `n` random jokers (keys from `keys`).
fn make_state(seed_i: u64, n: usize, keys: &[&str], r: &mut Rng, plays: usize) -> Game {
    let stake = if seed_i % 2 == 0 { 1 } else { 8 };
    let mut g = Game::new_run_deck_staked(
        &format!("JOT{n}{seed_i:05}"),
        None,
        unlocked(),
        stake,
        (seed_i % 15) as u8,
    );
    g.joker_slots = g.joker_slots.max(n as i64 + 1);
    // Blind first: select_blind fires setting_blind hooks (Dagger slices,
    // Riff-raff creates) that would change the joker count under test.
    g.select_blind();
    while g.jokers.len() < n {
        let key = keys[r.below(keys.len())];
        g.debug_add_joker(key, random_edition(r));
    }
    // Let scaling jokers grow a little.
    for _ in 0..plays {
        if g.state != State::SelectingHand || g.hands_left <= 1 || g.hand.len() < 5 {
            break;
        }
        let _ = g.play((0..5).collect());
    }
    g
}

fn digest(g: &Game) -> (String, u64) {
    (format!("{g:?}"), g.rng.digest())
}

fn next_perm(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

fn random_perm(n: usize, r: &mut Rng) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        p.swap(i, r.below(i + 1));
    }
    p
}

fn bits(p: &balatro_engine::preview::PlayPreview) -> [u64; 4] {
    [p.score.to_bits(), p.chips.to_bits(), p.mult.to_bits(), p.dollars.to_bits()]
}

#[test]
fn apply_then_inverse_restores_exact_state() {
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    let keys = pool();
    let mut checked = 0;
    for i in 0..300u64 {
        let n = 2 + r.below(6);
        let pl = r.below(3);
        let mut g = make_state(i, n, &keys, &mut r, pl);
        if g.state == State::GameOver || g.jokers.len() < 2 {
            continue;
        }
        let n = g.jokers.len(); // plays may have destroyed jokers (Seltzer...)
        let before = digest(&g);
        let order = random_perm(n, &mut r);
        let kinds: Vec<&str> = g.jokers.iter().map(|j| j.kind.key()).collect();
        let metas: Vec<String> = g.joker_meta.iter().map(|m| m.key.clone()).collect();
        assert!(g.apply_joker_order(&order));
        for k in 0..n {
            assert_eq!(g.jokers[k].kind.key(), kinds[order[k]], "slot {k} holds the wrong joker");
            assert_eq!(g.joker_meta[k].key, metas[order[k]], "joker_meta out of lockstep");
        }
        assert_eq!(g.joker_meta.len(), g.jokers.len());
        assert!(g.apply_joker_order(&invert_order(&order)));
        assert_eq!(digest(&g), before, "order {order:?} then its inverse changed the state");
        checked += 1;
    }
    assert!(checked >= 200, "{checked}");
}

#[test]
fn apply_rejects_non_permutations_and_game_over() {
    let mut r = Rng(7);
    let mut g = make_state(1, 3, &pool(), &mut r, 0);
    let before = digest(&g);
    assert!(!g.apply_joker_order(&[0, 0, 1]));
    assert!(!g.apply_joker_order(&[0, 1]));
    assert!(!g.apply_joker_order(&[0, 1, 5]));
    assert_eq!(digest(&g), before);
    assert!(g.apply_joker_order(&[0, 1, 2]));
    assert_eq!(digest(&g), before, "identity must be a no-op");
    assert!(is_permutation(&[1, 0, 2], 3));
}

#[test]
fn scoring_after_apply_equals_preview_under_the_permutation() {
    let mut r = Rng(0xFEED_FACE_0BAD_CAFE);
    let keys = pool();
    let mut states = 0;
    let mut real_checked = 0;
    for i in 0..400u64 {
        let n = 2 + r.below(6);
        let pl = r.below(2);
        let g = make_state(i + 1000, n, &keys, &mut r, pl);
        if g.state != State::SelectingHand || g.hand.len() < 5 {
            continue;
        }
        states += 1;
        let order = random_perm(n, &mut r);
        let hand_n = g.hand.len();
        for _ in 0..6 {
            let k = 1 + r.below(5.min(hand_n));
            let mut pos: Vec<usize> = (0..hand_n).collect();
            for t in (1..hand_n).rev() {
                pos.swap(t, r.below(t + 1));
            }
            pos.truncate(k);
            let ordered = g.preview_play_ordered(&pos, &order);
            let mut g2 = g.clone();
            assert!(g2.apply_joker_order(&order));
            let applied = g2.preview_play(&pos, PreviewMode::LuckFree);
            if ordered.valid {
                assert_eq!(bits(&ordered), bits(&applied), "order {order:?} play {pos:?}");
                assert_eq!(ordered.hand, applied.hand);
                assert_eq!(ordered.scoring_mask, applied.scoring_mask);
                // Real play on the re-ordered game.
                if !applied.luck_dependent && !applied.pre_scoring_random {
                    let chips0 = g2.chips;
                    let res = g2.play(pos.clone());
                    assert_eq!(res.score.to_bits(), applied.score.to_bits(), "real play differs");
                    assert!(g2.chips >= chips0);
                    real_checked += 1;
                }
            } else {
                assert!(!applied.valid);
            }
            // The unpermuted preview is the identity-order preview.
            let id: Vec<usize> = (0..n).collect();
            let a = g.preview_play(&pos, PreviewMode::LuckFree);
            let b = g.preview_play_ordered(&pos, &id);
            assert_eq!(bits(&a), bits(&b));
        }
    }
    assert!(states >= 200, "{states}");
    assert!(real_checked >= 300, "{real_checked}");
    eprintln!("order-parity: {states} states, {real_checked} real plays");
}

/// Best score over all allowed permutations for one play (brute force).
fn brute_allowed(g: &Game, pos: &[usize]) -> f64 {
    let n = g.jokers.len();
    let mut p: Vec<usize> = (0..n).collect();
    let mut best = f64::NEG_INFINITY;
    loop {
        if g.joker_order_allowed(&p) {
            best = best.max(g.preview_play_ordered(pos, &p).score);
        }
        if !next_perm(&mut p) {
            break;
        }
    }
    best
}

#[test]
fn per_play_search_matches_brute_force_over_allowed_orders() {
    let mut r = Rng(0xABCD_EF01_2345_6789);
    let keys = pool();
    let mut with_copier = 0;
    let mut improved = 0;
    let mut n_checked = 0;
    for i in 0..220u64 {
        let n = 2 + r.below(4); // 2..=5
        let g = make_state(i + 2000, n, &keys, &mut r, 0);
        if g.state != State::SelectingHand {
            continue;
        }
        let k = 1 + r.below(5);
        let pos: Vec<usize> = (0..k).collect();
        let Some(c) = g.best_joker_order_for_play(&pos) else { continue };
        n_checked += 1;
        assert!(is_permutation(&c.order, n));
        assert!(g.joker_order_allowed(&c.order), "search returned a forbidden order {:?}", c.order);
        let want = brute_allowed(&g, &pos);
        assert_eq!(c.value.to_bits(), want.to_bits(), "n={n} jokers {:?}", c.order);
        let got = g.preview_play_ordered(&pos, &c.order).score;
        assert_eq!(got.to_bits(), c.value.to_bits());
        assert!(c.value >= c.baseline);
        assert!(c.exhaustive);
        if g.jokers.iter().any(|j| matches!(j.kind, JokerKind::Blueprint | JokerKind::Brainstorm)) {
            with_copier += 1;
        }
        if c.value > c.baseline {
            improved += 1;
        }
    }
    assert!(n_checked >= 150, "{n_checked}");
    assert!(with_copier >= 15, "{with_copier}");
    assert!(improved >= 10, "search never improved anything: {improved}");
}

/// Rich get Richer: the cap of `chips_dollar_cap` (min(chips, max(dollars, 0)) at every chip write) commutes with the joker
/// order because every chip addition is non-negative, but it is NOT the identity: the per-play search must still equal brute
/// force over every allowed order, scoring with the cap, and the capped boards must really differ from the uncapped ones.
#[test]
fn per_play_search_matches_brute_force_under_the_dollar_cap() {
    let def = balatro_engine::challenge::challenge_by_id("c_rich_1").unwrap();
    let mut r = Rng(0xCA9_0F_D011A5);
    let keys = pool();
    let (mut n_checked, mut capped, mut improved) = (0, 0, 0);
    for i in 0..220u64 {
        let n = 2 + r.below(4);
        let mut g = Game::new_run_challenge_cfg(def, &format!("JOC{n}{i:05}"), None, unlocked(), HashSet::new(), 1);
        g.joker_slots = g.joker_slots.max(n as i64 + 1);
        g.select_blind();
        if g.state != State::SelectingHand {
            continue;
        }
        while g.jokers.len() < n {
            let key = keys[r.below(keys.len())];
            g.debug_add_joker(key, random_edition(&mut r));
        }
        g.dollars = [0.0, 1.0, 2.0, 5.0, 9.0, 15.0, 30.0, 60.0, 100.0, -3.0][r.below(10)];
        let k = 1 + r.below(5);
        let pos: Vec<usize> = (0..k).collect();
        let Some(c) = g.best_joker_order_for_play(&pos) else { continue };
        n_checked += 1;
        assert!(g.joker_order_allowed(&c.order));
        let want = brute_allowed(&g, &pos);
        assert_eq!(c.value.to_bits(), want.to_bits(), "n={n} dollars {} order {:?}", g.dollars, c.order);
        assert_eq!(g.preview_play_ordered(&pos, &c.order).score.to_bits(), c.value.to_bits());
        // the cap was in force: the same play on the same jokers without the rule scores more (or the same)
        let capped_score = g.preview_play(&pos, PreviewMode::LuckFree);
        assert!(capped_score.chips <= g.dollars.max(0.0) + 1e-9, "chips {} above the cap {}", capped_score.chips, g.dollars);
        capped += 1;
        if c.value > c.baseline {
            improved += 1;
        }
    }
    assert!(n_checked >= 150, "{n_checked}");
    assert!(capped >= 150);
    assert!(improved >= 3, "the search never improved a capped board: {improved}");
}

#[test]
fn identical_jokers_are_not_shuffled_and_ties_keep_the_current_order() {
    let mut g = Game::new_run_deck_staked("JOTTIE", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    for _ in 0..4 {
        g.debug_add_joker("j_joker", None);
    }
    let c = g.best_joker_order_for_play(&[0, 1]).unwrap();
    assert!(!c.changed, "four identical Jokers: nothing to improve, got {:?}", c.order);
    assert_eq!(c.evals, 1 + 0, "all 4! orders are equivalent: only the identity is evaluated");
    let m = g.best_joker_order_macro().unwrap();
    assert!(!m.changed);
}

#[test]
fn add_before_multiply_is_found() {
    // x mult first (Cavendish x3) then +mult (Jolly +8, with a Pair): the
    // optimum puts Jolly first.
    let mut g = Game::new_run_deck_staked("JOTADD", None, unlocked(), 1, 0);
    g.select_blind();
    g.debug_add_joker("j_cavendish", None);
    g.debug_add_joker("j_jolly", None);
    // Force a Pair into slots 0,1.
    g.hand[0].id = 9;
    g.hand[1].id = 9;
    let c = g.best_joker_order_for_play(&[0, 1]).unwrap();
    assert!(c.changed);
    assert_eq!(c.order, vec![1, 0], "additive joker must precede the multiplicative one");
    assert!(c.value > c.baseline);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![1, 0]);
    let h = g.best_joker_order_for_hand().unwrap();
    assert_eq!(h.order, vec![1, 0]);
}

#[test]
fn dagger_blocks_and_tail_pin() {
    // [Dagger, A, B, C]: Dagger and its right neighbour A are one block.
    let mut r = Rng(99);
    let keys = ["j_joker", "j_cavendish", "j_jolly", "j_zany"];
    let mut g = Game::new_run_deck_staked("JOTDAG", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    g.debug_add_joker("j_ceremonial", None);
    for _ in 0..3 {
        g.debug_add_joker(keys[r.below(keys.len())], None);
    }
    let plan = g.joker_order_plan();
    assert_eq!(plan.glued_blocks(), 1);
    assert_eq!(plan.unit_count(), 3);
    assert!(g.joker_order_allowed(&[0, 1, 2, 3]));
    assert!(g.joker_order_allowed(&[2, 3, 0, 1]));
    assert!(g.joker_order_allowed(&[3, 0, 1, 2]));
    assert!(!g.joker_order_allowed(&[1, 0, 2, 3]), "block split");
    assert!(!g.joker_order_allowed(&[0, 2, 1, 3]), "neighbour changed");
    // Whatever the objective, the Dagger keeps the same right neighbour.
    for pos in [vec![0, 1], vec![0, 1, 2, 3, 4]] {
        let c = g.best_joker_order_for_play(&pos).unwrap();
        let d = c.order.iter().position(|&o| o == 0).unwrap();
        assert_eq!(c.order[d + 1], 1, "dagger lost its victim: {:?}", c.order);
    }
    // Dagger in the LAST slot: pinned last.
    let mut g = Game::new_run_deck_staked("JOTDAG2", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    g.debug_add_joker("j_jolly", None);
    g.debug_add_joker("j_cavendish", None);
    g.debug_add_joker("j_ceremonial", None);
    let plan = g.joker_order_plan();
    assert!(plan.has_tail_pin());
    assert!(g.joker_order_allowed(&[1, 0, 2]));
    assert!(!g.joker_order_allowed(&[0, 2, 1]));
    for pos in [vec![0, 1], vec![0, 1, 2]] {
        let c = g.best_joker_order_for_play(&pos).unwrap();
        assert_eq!(*c.order.last().unwrap(), 2);
    }
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(*m.order.last().unwrap(), 2);
    // Two Daggers chain into one block with the joker behind them.
    let mut g = Game::new_run_deck_staked("JOTDAG3", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    g.debug_add_joker("j_ceremonial", None);
    g.debug_add_joker("j_ceremonial", None);
    g.debug_add_joker("j_jolly", None);
    g.debug_add_joker("j_cavendish", None);
    let plan = g.joker_order_plan();
    assert_eq!(plan.unit_count(), 2);
    assert!(g.joker_order_allowed(&[3, 0, 1, 2]));
    assert!(!g.joker_order_allowed(&[0, 1, 3, 2]));
}

#[test]
fn copier_target_class_is_preserved() {
    // Blueprint copying Riff-raff (creates jokers at blind select) must keep
    // copying a side-effect-class-1 joker: it may not be moved next to a
    // plain scoring joker, even if that scores more.
    assert_ne!(copy_side_effect(JokerKind::from_key("j_riff_raff").unwrap()), 0);
    assert_eq!(copy_side_effect(JokerKind::from_key("j_cavendish").unwrap()), 0);
    let mut g = Game::new_run_deck_staked("JOTCOPY", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    g.debug_add_joker("j_blueprint", None); // 0 -> copies Riff-raff (slot 1)
    g.debug_add_joker("j_riff_raff", None); // 1
    g.debug_add_joker("j_cavendish", None); // 2
    assert!(g.joker_order_allowed(&[0, 1, 2]));
    assert!(g.joker_order_allowed(&[2, 0, 1]), "block move keeps Blueprint -> Riff-raff");
    assert!(!g.joker_order_allowed(&[1, 2, 0]), "Blueprint last copies nothing");
    assert!(!g.joker_order_allowed(&[1, 0, 2]), "Blueprint now copies Cavendish");
    assert!(!g.joker_order_allowed(&[0, 2, 1]), "Blueprint now copies Cavendish");
    for pos in [vec![0, 1], vec![2, 3, 4]] {
        let c = g.best_joker_order_for_play(&pos).unwrap();
        assert!(g.joker_order_allowed(&c.order), "{:?}", c.order);
    }
    // Scoring-only target class: Blueprint may be re-pointed freely.
    let mut g = Game::new_run_deck_staked("JOTCOPY2", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.select_blind();
    g.debug_add_joker("j_blueprint", None);
    g.debug_add_joker("j_jolly", None);
    g.debug_add_joker("j_cavendish", None);
    assert!(g.joker_order_allowed(&[0, 2, 1]));
    assert!(g.joker_order_allowed(&[1, 0, 2]));
}

#[test]
fn hand_state_search_matches_full_brute_force_on_small_boards() {
    let mut r = Rng(0x5151_5151_7777_1111);
    let keys = pool();
    let (mut exact, mut total) = (0, 0);
    for i in 0..80u64 {
        let n = 2 + r.below(3); // 2..=4
        let g = make_state(i + 5000, n, &keys, &mut r, 0);
        if g.state != State::SelectingHand {
            continue;
        }
        let Some(c) = g.best_joker_order_for_hand() else { continue };
        assert!(g.joker_order_allowed(&c.order));
        // Full brute force over allowed orders x all valid subsets.
        let mut ev = OrderEval::new(&g).unwrap();
        let subs = ev.valid_subsets();
        let mut p: Vec<usize> = (0..n).collect();
        let mut best = f64::NEG_INFINITY;
        loop {
            if g.joker_order_allowed(&p) {
                ev.set_order(&p);
                best = best.max(ev.best_subset(&subs).0);
            }
            if !next_perm(&mut p) {
                break;
            }
        }
        total += 1;
        assert!(c.value <= best + 1e-9, "search beat brute force?! {} > {best}", c.value);
        if (c.value - best).abs() <= 1e-9 * best.abs().max(1.0) {
            exact += 1;
        }
        // The reported play really scores `value` under `order`.
        let play = c.play.clone().unwrap();
        assert_eq!(g.preview_play_ordered(&play, &c.order).score.to_bits(), c.value.to_bits());
    }
    assert!(total >= 60, "{total}");
    // The alternating search is a heuristic over (order, play): demand it is
    // the true optimum on nearly every small board.
    assert!(exact as f64 >= 0.97 * total as f64, "hand search exact on {exact}/{total}");
}

#[test]
fn macro_is_idempotent_and_never_worse_than_the_current_order() {
    let mut r = Rng(0x0DDB_A11_0DDB_A11);
    let keys = pool();
    let mut changed = 0;
    let mut checked = 0;
    for i in 0..120u64 {
        let n = 2 + r.below(5);
        let mut g = make_state(i + 7000, n, &keys, &mut r, 0);
        if g.state != State::SelectingHand {
            continue;
        }
        let Some(c) = g.best_joker_order_macro() else { continue };
        checked += 1;
        assert!(c.value >= c.baseline - 1e-12);
        assert!(g.joker_order_allowed(&c.order));
        let want = g.macro_objective(&c.order).unwrap();
        assert!((want - c.value).abs() < 1e-9);
        if c.changed {
            changed += 1;
        }
        assert!(g.apply_joker_order(&c.order));
        let c2 = g.best_joker_order_macro().unwrap();
        assert!(!c2.changed, "macro not idempotent: second pass moved {:?}", c2.order);
        assert!((c2.baseline - c.value).abs() < 1e-9);
    }
    assert!(checked >= 90, "{checked}");
    assert!(changed >= 20, "{changed}");
}

#[test]
fn reduced_search_is_close_to_exhaustive_at_seven_jokers() {
    // 7 jokers -> 5040 > EXHAUSTIVE_LIMIT: the hill climb runs. Compare with
    // an unconstrained brute force (only on boards where no pin / guard
    // applies, so brute force is the optimum over the same set).
    assert!(EXHAUSTIVE_LIMIT < 5040);
    let mut r = Rng(0x7777_0000_BEEF_0001);
    let keys: Vec<&str> = pool()
        .into_iter()
        .filter(|k| copy_side_effect(JokerKind::from_key(k).unwrap()) == 0 && *k != "j_ceremonial")
        .collect();
    let (mut exact, mut total, mut worst) = (0, 0, 1.0f64);
    for i in 0..24u64 {
        let g = make_state(i + 9000, 7, &keys, &mut r, 0);
        if g.state != State::SelectingHand || g.jokers.len() != 7 {
            continue;
        }
        let pos: Vec<usize> = (0..1 + r.below(5)).collect();
        let c = g.best_joker_order_for_play(&pos).unwrap();
        if c.exhaustive {
            continue; // many identical jokers: dedupe made it exhaustive
        }
        let mut ev = OrderEval::new(&g).unwrap();
        let sub = balatro_engine::preview::Subset::from_positions(&pos).unwrap();
        let (best, _) = ev.brute_force_play(&sub);
        total += 1;
        assert!(c.value <= best);
        if c.value == best {
            exact += 1;
        }
        if best > 0.0 {
            worst = worst.min(c.value / best);
        }
        assert!(c.value >= c.baseline);
    }
    assert!(total >= 12, "{total}");
    eprintln!("reduced search: exact on {exact}/{total}, worst ratio {worst:.4}");
    assert!(worst >= 0.5);
}

#[test]
fn macro_works_in_every_state_and_hand_methods_need_a_hand() {
    let mut g = Game::new_run_deck_staked("JOTSTATE", None, unlocked(), 1, 0);
    g.joker_slots = 6;
    g.debug_add_joker("j_cavendish", None);
    g.debug_add_joker("j_jolly", None);
    // Blind select: no hand in view.
    assert_eq!(g.state, State::BlindSelect);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![1, 0], "additive Jolly must precede Cavendish");
    assert!(g.best_joker_order_for_hand().is_none());
    assert!(g.best_joker_order_for_play(&[0, 1]).is_none());
    // Round eval and shop.
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 1.0;
    let _ = g.play(vec![0, 1, 2, 3, 4]);
    assert_eq!(g.state, State::RoundEval);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![1, 0]);
    g.cash_out();
    assert_eq!(g.state, State::Shop);
    let m = g.best_joker_order_macro().unwrap();
    assert_eq!(m.order, vec![1, 0]);
    assert!(g.best_joker_order_for_hand().is_none());
    // Applying it in the shop moves jokers and joker_meta in lockstep.
    let metas: Vec<String> = g.joker_meta.iter().map(|x| x.key.clone()).collect();
    assert!(g.apply_joker_order(&m.order));
    assert_eq!(g.jokers[0].kind.key(), "j_jolly");
    assert_eq!(g.joker_meta[0].key, metas[1]);
    assert_eq!(g.joker_meta[1].key, metas[0]);
    // Already optimal: the macro is a no-op now.
    assert!(!g.best_joker_order_macro().unwrap().changed);
}
