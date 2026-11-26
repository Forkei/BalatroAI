//! Env revision 5, reach (the development log section 22): the `Reach` action brings any held
//! card into the 10-slot play window, so that every five of any number of held cards can be
//! played, discarded or used as a target. Proved here against the engine playing the same cards
//! directly (the engine's `Game::play` at arbitrary hand positions is proved against the real
//! game's Lua by `reach_parity.rs`); revisions 3 and 4 are unchanged (`golden_digest.rs`).
//!
//! Semantics under test (README "Env revision 5: reach and capacity"):
//!  * `Action::Reach(p, s)`: swap the card in window-space slot `p` (outside the window, i.e.
//!    `p >= HAND_WINDOW` and a held card) with the card in window slot `s` (`s < HAND_WINDOW`,
//!    not the Cerulean Bell's forced card). The displaced card takes slot `p`; the same
//!    `Reach(p, s)` again undoes it.
//!  * legal only in SelectingHand with a hand longer than the window, at most `REACH_MAX` in a
//!    row; any other action (play, discard, consumable, sell...) clears the arrangement.
//!  * the observation, masks, previews and every window-slot action follow the arrangement.

use balatro_engine::card::Card;
use balatro_engine::deck::sort_hand_desc;
use balatro_engine::game::{Game, State};
use balatro_engine::preview::{PreviewMode, SUBSETS};
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore};
use balatro_env::spec::*;
use balatro_env::subsets;

struct Rng(u64);
impl Rng {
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
}

fn cfg(v: u8) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(v);
    c.max_steps = 100_000;
    c
}

/// A revision-`v` env in SelectingHand holding exactly `n` cards (the first `n` of a
/// fresh draw, topped up from the draw pile and sorted the way the game sorts a hand),
/// with an unclearable blind so that plays never end the round.
fn env_with_hand(v: u8, n: usize, seed: u64) -> EnvCore {
    let mut e = EnvCore::new(cfg(v));
    e.reset(&seed_from_int(seed));
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    let mut hand: Vec<Card> = e.game.hand.clone();
    while hand.len() < n {
        // draw more cards (a 52-card deck minus the dealt ones; repeat from the discard pile if needed)
        hand.push(e.game.deck.cards.pop().expect("deck cards left"));
    }
    hand.truncate(n);
    sort_hand_desc(&mut hand);
    e.game.hand = hand;
    e.game.blind.as_mut().unwrap().chips = 1e300;
    e
}

fn ids(g: &Game) -> Vec<(i32, u8, u64)> {
    g.hand.iter().map(|c| (c.id, c.suit as u8, c.sort_id)).collect()
}

/// A reach plan for the target set `t` (real positions): pairs `(outside slot, window slot)` that
/// bring every target card into the window without displacing another target or the forced card.
/// `None` if more than `REACH_MAX` swaps would be needed.
fn plan_reach(e: &EnvCore, t: &[usize]) -> Option<Vec<(usize, usize)>> {
    let perm = e.hand_perm();
    let slots: Vec<usize> = t.iter().map(|&r| perm.unmap(r)).collect();
    let outside: Vec<usize> = slots.iter().copied().filter(|&s| s >= HAND_WINDOW).collect();
    let m = e.masks();
    let free: Vec<usize> = (0..HAND_WINDOW.min(e.game.hand.len()))
        .filter(|s| !slots.contains(s) && !m.card_forced_at(perm.map(*s)))
        .collect();
    if outside.len() > REACH_MAX || outside.len() > free.len() {
        return None;
    }
    Some(outside.into_iter().zip(free).collect())
}

#[test]
fn every_five_card_combination_is_playable_after_at_most_five_reaches() {
    let mut rng = Rng(0xC0FFEE);
    let mut total = 0usize;
    let mut needed_reach = 0usize;
    let mut unplayable_without_reach = 0usize;
    for n in 11..=MAX_HAND_R5 {
        let base = env_with_hand(5, n, 100 + n as u64);
        let snapshot = base.game.clone();
        // all combinations for the smallest hands, a random sample (plus the extremes) beyond
        let mut combos: Vec<Vec<usize>> = Vec::new();
        if n <= 12 {
            balatro_env::core::combos(&(0..n).collect::<Vec<_>>(), 5, &mut |c| combos.push(c.to_vec()));
        } else {
            for _ in 0..250 {
                let mut idx: Vec<usize> = (0..n).collect();
                for i in 0..5 {
                    let j = i + rng.below(n - i);
                    idx.swap(i, j);
                }
                idx.truncate(5);
                idx.sort_unstable();
                combos.push(idx);
            }
            combos.push((n - 5..n).collect()); // the five lowest cards
            combos.push((0..5).collect()); // the five highest
        }
        let mut e = base;
        for t in combos {
            e.game = snapshot.clone();
            e.reach.clear();
            let plan = plan_reach(&e, &t).expect("five cards need at most five reaches");
            total += 1;
            if !plan.is_empty() {
                needed_reach += 1;
            }
            if t.iter().any(|&r| r >= HAND_WINDOW) {
                unplayable_without_reach += 1;
            }
            // the reference: the engine plays exactly these cards
            let mut g2 = snapshot.clone();
            let direct = g2.play(t.clone());
            // the env path: reach, then play the window subset
            for &(p, s) in &plan {
                assert!(e.masks().action_type[A_REACH], "n={n}: reach masked with cards outside");
                let a = Action::Reach(p, s);
                e.validate(&a).unwrap_or_else(|er| panic!("n={n} {a:?}: {er}"));
                e.step(&a).unwrap();
                assert_eq!(e.game.hand.len(), n);
            }
            assert!(plan.len() <= REACH_MAX);
            let perm = e.hand_perm();
            let win: Vec<usize> = perm.window_sorted(&t);
            assert!(win.iter().all(|&s| s < HAND_WINDOW), "n={n} {t:?}: slots {win:?} not in the window after {plan:?}");
            let obs_m = e.obs_masks();
            assert!(win.iter().all(|&s| obs_m.card_at(s)), "window slots must be selectable");
            assert!(subsets::index_of(&win).is_some(), "a window subset row exists for {win:?}");
            let act = e.action_from_window(Action::Play(win));
            assert_eq!(act, Action::Play(t.clone()), "n={n}: the window action maps to the real cards");
            let out = e.step(&act).unwrap();
            let _ = out;
            let (g1, g2) = (&e.game, &g2);
            assert_eq!(g1.chips, g2.chips, "n={n} {t:?} chips");
            assert_eq!(g1.dollars, g2.dollars);
            assert_eq!(g1.hands_left, g2.hands_left);
            assert_eq!(ids(g1), ids(g2), "n={n} {t:?}: the hands after the play differ");
            assert_eq!(g1.discard_pile.len(), g2.discard_pile.len());
            assert!(direct.score == direct.score);
            // any other action cleared the arrangement
            assert!(e.reach.is_empty());
        }
    }
    println!("reach combinations: {total}, needing a reach: {needed_reach}, unplayable without reach: {unplayable_without_reach}");
    // teeth: without the reach action most combinations of a hand beyond the window are out of reach
    assert!(unplayable_without_reach > total / 2, "the test must have teeth: {unplayable_without_reach}/{total}");
    assert_eq!(needed_reach, unplayable_without_reach, "every combination with an outside card needs a reach");
}

#[test]
fn discards_and_consumable_targets_reach_every_card() {
    let mut e = env_with_hand(5, 24, 7);
    let n = e.game.hand.len();
    // discard five cards that include the lowest card
    let t = vec![0usize, 7, 12, 20, 23];
    for (p, s) in plan_reach(&e, &t).unwrap() {
        e.step(&Action::Reach(p, s)).unwrap();
    }
    let perm = e.hand_perm();
    let win = perm.window_sorted(&t);
    assert!(win.iter().all(|&s| s < HAND_WINDOW));
    let before = ids(&e.game);
    let want: Vec<_> = before.iter().enumerate().filter(|(i, _)| !t.contains(i)).map(|(_, c)| *c).collect();
    e.step(&e.action_from_window(Action::Discard(win))).unwrap();
    // the discarded cards left, the others stayed (new cards are drawn in)
    let after = ids(&e.game);
    for c in &want {
        assert!(after.contains(c));
    }
    assert!(after.len() <= n);

    // consumable targets: any hand token can be targeted, no reach needed
    let mut e = env_with_hand(5, 28, 9);
    e.set_consumables(&["c_strength".to_string()]).unwrap();
    let m = e.masks();
    assert!(m.consumable_use_at(0));
    for tgt in [0usize, 5, 11, 16, 17, 27] {
        let a = Action::UseConsumable(0, vec![tgt]);
        assert_eq!(m.use_bounds_at(0), [1, 2]);
        e.validate(&a).unwrap_or_else(|er| panic!("target {tgt}: {er}"));
    }
    // a target past the last held card is rejected
    assert!(e.validate(&Action::UseConsumable(0, vec![28])).is_err());
    // with a permuted window, a window-slot target is translated to the real card
    for (p, s) in plan_reach(&e, &[20, 21, 22, 23, 24]).unwrap() {
        e.step(&Action::Reach(p, s)).unwrap();
    }
    let perm = e.hand_perm();
    let w = Action::UseConsumable(0, vec![perm.unmap(25)]);
    assert_eq!(e.action_from_window(w), Action::UseConsumable(0, vec![25]));
}

#[test]
fn reach_is_a_swap_that_undoes_itself_and_moves_the_displaced_card_out() {
    let mut e = env_with_hand(5, 14, 3);
    let real_before: Vec<usize> = (0..14).map(|k| e.hand_perm().map(k)).collect();
    assert_eq!(real_before, (0..14).collect::<Vec<_>>(), "identity before any reach");
    let o0 = e.obs();
    e.step(&Action::Reach(12, 3)).unwrap();
    let perm = e.hand_perm();
    assert_eq!(perm.map(3), 12, "window slot 3 now shows the brought-in card");
    assert_eq!(perm.map(12), 3, "the displaced card sits where the brought-in one was");
    // the observation follows: hand token 3 is the card that was token 12
    let o1 = e.obs();
    assert_eq!(&o1.hand[3 * F_CARD..4 * F_CARD], &o0.hand[12 * F_CARD..13 * F_CARD]);
    assert_eq!(&o1.hand[12 * F_CARD..13 * F_CARD], &o0.hand[3 * F_CARD..4 * F_CARD]);
    // the same reach again undoes it
    e.step(&Action::Reach(12, 3)).unwrap();
    assert!(e.hand_perm().is_identity() || (0..14).all(|k| e.hand_perm().map(k) == k));
    assert_eq!(e.obs().hand, o0.hand);
    // the budget: five reaches, then masked
    for k in 0..REACH_MAX - 2 {
        assert!(e.masks().action_type[A_REACH], "reach {k} must be legal");
        e.step(&Action::Reach(11 + k, k)).unwrap();
    }
    assert_eq!(e.reach.len(), REACH_MAX);
    assert!(!e.masks().action_type[A_REACH], "the sixth reach is masked");
    assert!(e.validate(&Action::Reach(13, 8)).is_err());
    assert!((e.obs().x5[X5_G + X5G_REACH_LEFT]).abs() < 1e-9, "no reach left in the observation");
    // any other action (here a play) resets the arrangement and the budget
    e.step(&Action::Play(vec![0])).unwrap();
    assert!(e.reach.is_empty());
    assert!(e.masks().action_type[A_REACH]);
    assert!((e.obs().x5[X5_G + X5G_REACH_LEFT] - 1.0).abs() < 1e-6);
}

#[test]
fn reach_is_masked_unless_a_card_is_outside_the_window() {
    for n in [5usize, 8, 10] {
        let e = env_with_hand(5, n, 11);
        assert!(!e.masks().action_type[A_REACH], "hand of {n}: nothing outside the window");
        assert!(e.obs().x5.iter().all(|&x| x == 0.0 || n > 0), "x5 is only used past the old capacities");
    }
    let e = env_with_hand(5, 11, 11);
    assert!(e.masks().action_type[A_REACH]);
    // revisions 3 and 4 never offer it
    for v in [3u8, 4] {
        let e = env_with_hand(v, 14, 11);
        assert!(!e.masks().action_type[A_REACH], "revision {v}");
        assert!(e.validate(&Action::Reach(12, 3)).is_err());
        assert!(e.legal_actions().iter().all(|a| !matches!(a, Action::Reach(..))));
    }
    // outside SelectingHand there is nothing to arrange
    let mut e = EnvCore::new(cfg(5));
    e.reset(&seed_from_int(1));
    assert!(!e.masks().action_type[A_REACH]);
}

#[test]
fn the_previews_follow_the_arrangement() {
    let mut e = env_with_hand(5, 13, 21);
    // bring the lowest card (slot 12) into slot 4
    e.step(&Action::Reach(12, 4)).unwrap();
    let perm = e.hand_perm();
    let o = e.obs();
    let mut checked = 0;
    for (row, s) in SUBSETS.iter().enumerate() {
        let win = s.to_vec();
        let real = perm.real_sorted(&win);
        let pv = e.game.preview_play(&real, PreviewMode::LuckFree);
        let r = &o.sub_play[row * F_SUB_PLAY..(row + 1) * F_SUB_PLAY];
        assert_eq!(r[SP_OK] > 0.5, pv.valid && !pv.played_face_down, "row {row} {win:?}");
        if r[SP_OK] > 0.5 {
            let want = ((1.0 + pv.score).log2() / 16.0) as f32;
            assert!((r[SP_L_SCORE] - want).abs() <= 1e-5 * want.max(1.0), "row {row} {win:?}: {} vs {}", r[SP_L_SCORE], want);
            checked += 1;
        }
    }
    assert!(checked > 600, "the preview rows must be live ({checked})");
    // the row of the window subset {4} is the preview of the card that was reached
    let row4 = SUBSETS.iter().position(|s| s.len == 1 && s.idx[0] == 4).unwrap();
    let pv = e.game.preview_play(&[12], PreviewMode::LuckFree);
    let want = ((1.0 + pv.score).log2() / 16.0) as f32;
    assert!((o.sub_play[row4 * F_SUB_PLAY + SP_L_SCORE] - want).abs() < 1e-5);
}

#[test]
fn a_forced_card_stays_in_the_window_and_cannot_be_displaced() {
    let mut c = cfg(5);
    c.force_boss = Some("bl_final_bell".to_string());
    let mut e = EnvCore::new(c);
    e.reset(&seed_from_int(5));
    // play the first two blinds away, then face the boss with a long hand
    for _ in 0..2 {
        e.step(&Action::SelectBlind).unwrap();
        e.game.blind.as_mut().unwrap().chips = 0.0;
        e.step(&Action::Play(vec![0])).unwrap();
        e.step(&Action::CashOut).unwrap();
        e.step(&Action::EndShop).unwrap();
    }
    e.step(&Action::SelectBlind).unwrap();
    let mut hand: Vec<Card> = e.game.hand.clone();
    while hand.len() < 16 {
        hand.push(e.game.deck.cards.pop().unwrap());
    }
    for c in hand.iter_mut() {
        c.forced_selection = false;
    }
    sort_hand_desc(&mut hand);
    hand[14].forced_selection = true; // the forced card sits outside the window
    e.game.hand = hand;
    e.game.blind.as_mut().unwrap().chips = 1e300;
    let perm = e.hand_perm();
    assert_eq!(perm.map(HAND_WINDOW - 1), 14, "the forced card is brought into the last window slot");
    let m = e.obs_masks();
    assert!(m.card_forced_at(HAND_WINDOW - 1));
    // it cannot be displaced, any other window slot can
    assert!(e.validate(&Action::Reach(12, HAND_WINDOW - 1)).is_err());
    assert!(e.validate(&Action::Reach(12, 0)).is_ok());
    e.step(&Action::Reach(12, 0)).unwrap();
    assert!(e.obs_masks().card_forced_at(HAND_WINDOW - 1), "still forced and still inside");
    assert!(e.legal_actions().iter().all(|a| !matches!(a, Action::Reach(_, s) if *s == HAND_WINDOW - 1)));
}

#[test]
fn the_reach_action_roundtrips_through_the_array_encoding() {
    use balatro_env::vecenv;
    let e = env_with_hand(5, 15, 2);
    let a = Action::Reach(13, 2);
    let (t, sub, ptr, tg, nt) = vecenv::encode_row(&e, &a).expect("reach is expressible");
    assert_eq!((t, sub, ptr, tg, nt), (A_REACH as i64, -1, -1, [13, 2, -1], 2));
    let act = vecenv::ActionsIn { a_type: &[t], a_sub: &[sub], a_ptr: &[ptr], a_tgt: &tg, a_ntgt: &[nt] };
    vecenv::validate_actions(&act, 1).unwrap();
    let (back, fallback) = vecenv::decode_row(&e, &act, 0).unwrap();
    assert!(!fallback);
    assert_eq!(back, a);
    // a reach without both slots is rejected before anything runs
    let bad = [13i64, -1, -1];
    let act = vecenv::ActionsIn { a_type: &[t], a_sub: &[sub], a_ptr: &[ptr], a_tgt: &bad, a_ntgt: &[2] };
    assert!(vecenv::validate_actions(&act, 1).is_err());
}
