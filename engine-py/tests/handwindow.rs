//! The hand window (D3 / D4 of the hand-size work).
//!
//! * Cerulean Bell with its forced card OUTSIDE the 10-slot window: the
//!   observation swaps it into window slot 9 (`HandPerm`), and hand tokens,
//!   `card_mask`, `card_forced_mask`, `sub_play` rows, `a_sub` decoding and hand
//!   targets all speak window slots. Proof: an env whose hand is PHYSICALLY
//!   reordered (forced card moved to slot 9) is the reference; the permuted
//!   view of the real env must equal it, and executing a window row must do the
//!   same thing in both.
//! * Bell rule against the Lua (blind.lua:572-587, cardarea.lua:188-205): exactly
//!   one card is forced, it stays highlighted, so every play and every discard
//!   must include it; `masks()` / `validate` enforce that for any slot.
//! * Hidden cards leak nothing through the preview with 9-16 card hands.

use balatro_engine::game::{BlindKind, BlindState, State};
use balatro_engine::preview::SUBSETS;
use balatro_env::core::{Action, EnvConfig, EnvCore, HandPerm, UnlockMode};
use balatro_env::spec::*;

fn cfg() -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Fresh;
    c.max_steps = 400;
    c
}

/// A boss round with a `hand_size`-card hand; `setup` edits the game first
/// (jokers, deck) before the blind is selected and the hand is drawn.
fn boss_env(
    seed: &str,
    boss: &str,
    hand_size: usize,
    setup: impl FnOnce(&mut balatro_engine::game::Game),
) -> EnvCore {
    let mut e = EnvCore::new(cfg());
    e.reset(seed);
    let g = &mut e.game;
    g.blind_states = [BlindState::Defeated, BlindState::Defeated, BlindState::Select];
    g.blind_on_deck = BlindKind::Boss;
    g.boss = boss.to_string();
    g.hand_size = hand_size as i64;
    setup(g);
    e.step(&Action::SelectBlind).expect("select the boss blind");
    assert_eq!(e.game.state, State::SelectingHand);
    e
}

/// A Cerulean Bell round with a `hand_size`-card hand (plain cards: no jokers,
/// no Steel, so held-card order cannot matter).
fn bell_env(seed: &str, hand_size: usize) -> EnvCore {
    boss_env(seed, "bl_final_bell", hand_size, |_| {})
}

fn forced_index(e: &EnvCore) -> Option<usize> {
    let v: Vec<usize> = (0..e.game.hand.len()).filter(|&i| e.game.hand[i].forced_selection).collect();
    assert!(v.len() <= 1, "more than one forced card: {v:?}");
    v.first().copied()
}

#[test]
fn bell_forces_exactly_one_card_that_every_play_and_discard_must_contain() {
    // blind.lua:574-586: if no card is forced, one uniformly random hand card
    // gets `forced_selection` and is highlighted; cardarea.lua:188 / 203: a
    // forced card can neither be unhighlighted nor cleared by unhighlight_all.
    let mut seen_far = 0;
    for i in 0..60 {
        let e = bell_env(&format!("BELL{i:03}"), 12);
        assert_eq!(e.game.hand.len(), 12);
        let f = forced_index(&e).expect("Bell forced a card");
        let m = e.masks();
        assert!(m.card_forced[f] && m.card_forced.iter().filter(|&&b| b).count() == 1);
        for (r, sub) in SUBSETS.iter().enumerate() {
            let real = sub.to_vec();
            let has = real.contains(&f);
            let ok = e.validate(&Action::Play(real.clone())).is_ok();
            let ok_d = e.validate(&Action::Discard(real.clone())).is_ok();
            assert_eq!(ok, has && real.iter().all(|&p| p < e.game.hand.len()), "play row {r} {real:?} forced {f}");
            assert_eq!(ok_d, has && real.iter().all(|&p| p < e.game.hand.len()), "discard row {r} {real:?} forced {f}");
        }
        seen_far += (f >= HAND_WINDOW) as usize;
    }
    assert!(seen_far >= 5, "Bell forced a card outside the window only {seen_far} times");
}

#[test]
fn bell_card_outside_the_window_is_brought_in_consistently() {
    let (mut far, mut near) = (0, 0);
    for i in 0..120 {
        let e = bell_env(&format!("BELLP{i:03}"), 12 + i % 5);
        let n = e.game.hand.len();
        let f = forced_index(&e).unwrap();
        let perm = e.hand_perm();
        if f < HAND_WINDOW {
            near += 1;
            assert!(perm.is_identity());
            assert_eq!(e.obs_masks(), e.masks());
            continue;
        }
        far += 1;
        assert!(!perm.is_identity());
        assert_eq!(perm.map(HAND_WINDOW - 1), f);
        assert_eq!(perm.map(f), HAND_WINDOW - 1);
        // reference: the same game with the forced card PHYSICALLY moved to slot 9
        let mut r = e.clone();
        r.game.hand.swap(HAND_WINDOW - 1, f);
        assert_eq!(forced_index(&r), Some(HAND_WINDOW - 1));
        assert!(r.hand_perm().is_identity());
        // observation: hand tokens, masks, preview rows, g_pv
        let (o, orf) = (e.obs(), r.obs());
        assert_eq!(o.hand, orf.hand, "hand tokens");
        assert_eq!(o.sub_play, orf.sub_play, "sub_play rows");
        assert_eq!(o.g_pv, orf.g_pv, "g_pv");
        assert_eq!(o.global, orf.global);
        assert_eq!(e.obs_masks(), r.masks(), "exported masks are the reference's real masks");
        let wm = e.obs_masks();
        assert!(wm.card_forced[HAND_WINDOW - 1] && wm.card_forced.iter().filter(|&&b| b).count() == 1);
        // the policy-visible token of slot 9 is the forced card
        assert_eq!(o.hand[(HAND_WINDOW - 1) * F_CARD + C_FORCED], 1.0);
        // the real (validation) masks are untouched
        assert!(e.masks().card_forced[f]);
        // action decoding: every window row means the same cards in both envs
        let mut checked = 0;
        for (row, sub) in SUBSETS.iter().enumerate() {
            let win = sub.to_vec();
            let play = e.action_from_window(Action::Play(win.clone()));
            let want = {
                let mut v: Vec<usize> = win.iter().map(|&k| if k == HAND_WINDOW - 1 { f } else if k == f { HAND_WINDOW - 1 } else { k }).collect();
                v.sort_unstable();
                v
            };
            assert_eq!(play, Action::Play(want.clone()), "decode row {row}");
            // legal iff it names the forced slot (slot 9 of the window) and only present cards
            let legal_win = win.contains(&(HAND_WINDOW - 1)) && win.iter().all(|&k| k < n.min(HAND_WINDOW));
            assert_eq!(e.validate(&play).is_ok(), legal_win, "row {row} {win:?}");
            assert_eq!(r.validate(&Action::Play(win.clone())).is_ok(), legal_win, "reference row {row}");
            // executing it gives the same score as the physically reordered game
            if legal_win && row % 7 == 0 && win.len() <= 5 {
                let mut a = e.clone();
                let mut b = r.clone();
                let (oa, ob) = (a.step(&play).unwrap(), b.step(&Action::Play(win.clone())).unwrap());
                assert_eq!(a.game.chips.to_bits(), b.game.chips.to_bits(), "score of row {row}");
                assert_eq!(oa.reward.to_bits(), ob.reward.to_bits());
                checked += 1;
            }
        }
        assert!(checked > 3);
        // hand targets (consumables in the blind) translate the same way
        let tgt = e.action_from_window(Action::UseConsumable(0, vec![HAND_WINDOW - 1, 0]));
        assert_eq!(tgt, Action::UseConsumable(0, vec![0, f]));
        // the action is an involution
        for k in 0..MAX_HAND {
            assert_eq!(perm.map(perm.map(k)), k);
        }
        // discards too
        let d = e.action_from_window(Action::Discard(vec![HAND_WINDOW - 1]));
        assert_eq!(d, Action::Discard(vec![f]));
        assert!(e.validate(&d).is_ok());
        // the fallback / tactician interface (real positions) is untouched
        assert!(e.legal_actions().iter().all(|a| match a {
            Action::Play(p) | Action::Discard(p) => p.contains(&f),
            _ => true,
        }));
    }
    assert!(far >= 10 && near >= 10, "far {far} near {near}");
}

/// `action_to_window` is the inverse of `action_from_window` on every legal
/// action (real positions) of Bell states, outside and inside the window: the
/// python bridge helpers `to_real_action` / `to_window_action` are these.
#[test]
fn action_to_window_inverts_action_from_window() {
    let mut far = 0;
    for i in 0..80 {
        let e = bell_env(&format!("A2W{i:03}"), 11 + i % 5);
        let f = forced_index(&e).expect("Bell forces a card");
        if f >= HAND_WINDOW {
            far += 1;
        }
        let perm = e.hand_perm();
        for a in e.legal_actions() {
            let w = e.action_to_window(a.clone());
            assert_eq!(e.action_from_window(w.clone()), a, "roundtrip of {a:?}");
            if let (Action::Play(p) | Action::Discard(p), false) = (&a, perm.is_identity()) {
                assert!(p.contains(&f));
                // the forced card is window slot 9 in the window view
                if let Action::Play(wp) | Action::Discard(wp) = &w {
                    assert!(wp.contains(&(HAND_WINDOW - 1)), "{wp:?}");
                    assert!(wp.windows(2).all(|x| x[0] < x[1]));
                }
            }
        }
    }
    assert!(far >= 8, "{far}");
}

/// The packed array path (`step_arrays`): a_sub rows with the Bell card outside
/// the window are decoded to the real cards, executed, and the exported obs /
/// mask rows are the window view of the new state.
#[test]
fn array_path_decodes_window_rows_and_exports_window_masks() {
    use balatro_env::packed::{MASK_B, MASK_B_FIELDS, MASK_I, MAX_TGT, OBS_F, OBS_I};
    use balatro_env::subsets;
    use balatro_env::vecenv::{ActionsIn, OutBufs, VecCore};
    let n = 24;
    let seeds: Vec<String> = (0..n).map(|i| format!("ARR{i:03}")).collect();
    let mut vc = VecCore::new(n, cfg(), Some(2)).unwrap();
    let mut out = OutBufs::new(n);
    let p = out.ptrs();
    vc.reset_arrays(&seeds, &p);
    // lanes in Bell rounds whose forced card sits outside the window
    let mut shadows: Vec<EnvCore> = Vec::new();
    let mut i = 0usize;
    for lane in 0..n {
        let e = loop {
            i += 1;
            let e = bell_env(&format!("ARRB{i:04}"), 12 + i % 4);
            if forced_index(&e).is_some_and(|f| f >= HAND_WINDOW) {
                break e;
            }
        };
        vc.slots[lane].masks = e.masks();
        vc.slots[lane].core = e.clone();
        shadows.push(e);
    }
    let (mut t, mut s, mut ptr, mut g, mut k) =
        (vec![A_PLAY as i64; n], vec![-1i64; n], vec![-1i64; n], vec![-1i64; n * MAX_TGT], vec![0i64; n]);
    let mut expect_real: Vec<Vec<usize>> = Vec::new();
    for lane in 0..n {
        // a window play of the forced slot 9 plus lane % 4 cards of the top slots
        let mut win: Vec<usize> = (0..lane % 4).collect();
        win.push(HAND_WINDOW - 1);
        s[lane] = subsets::index_of(&win).unwrap() as i64;
        let f = forced_index(&shadows[lane]).unwrap();
        let mut real: Vec<usize> = (0..lane % 4).collect();
        real.push(f);
        expect_real.push(real);
        if lane % 3 == 0 {
            t[lane] = A_DISCARD as i64; // discards decode through the same rows
        }
    }
    let act = ActionsIn { a_type: &t, a_sub: &s, a_ptr: &ptr, a_tgt: &g, a_ntgt: &k };
    let ptrs = out.ptrs();
    vc.step_arrays(&act, &ptrs).expect("every window row naming the forced slot is legal");
    let _ = (&mut ptr, &mut g, &mut k);
    for lane in 0..n {
        let mut sh = shadows[lane].clone();
        let a = if lane % 3 == 0 {
            Action::Discard(expect_real[lane].clone())
        } else {
            Action::Play(expect_real[lane].clone())
        };
        let want = sh.step(&a).unwrap();
        let core = &vc.slots[lane].core;
        assert_eq!(core.game.chips.to_bits(), sh.game.chips.to_bits(), "lane {lane}");
        assert_eq!(out.reward[lane].to_bits(), (want.reward as f32).to_bits(), "lane {lane} reward");
        // exported rows are the policy view of the NEW state
        let mut f = vec![0f32; OBS_F];
        let mut ids = vec![0i64; OBS_I];
        core.obs_into(&mut f, &mut ids);
        assert_eq!(&out.obs_f[lane * OBS_F..(lane + 1) * OBS_F], &f[..], "lane {lane} obs row");
        let (mut b, mut mi) = (vec![0u8; MASK_B], vec![0i32; MASK_I]);
        core.obs_masks().write_into(&mut b, &mut mi);
        assert_eq!(&out.mask_b[lane * MASK_B..(lane + 1) * MASK_B], &b[..], "lane {lane} mask row");
        let _ = MASK_B_FIELDS;
    }
}

/// The in-round tactician works in REAL hand positions on the already-translated
/// action: with the Bell card outside the window it still plays a legal set that
/// contains the forced card (and the policy's window action is translated first).
#[test]
fn tactician_plays_legal_sets_with_the_forced_card_outside_the_window() {
    use balatro_engine::tactics::{Scope, TacticianKind};
    let mut played = 0;
    for i in 0..80 {
        let mut c = cfg();
        c.tactician = Some(TacticianKind::MaxPlay);
        c.tactician_scope = Scope::Plays;
        let mut e = EnvCore::new(c);
        e.reset(&format!("TACW{i:03}"));
        e.build_boss_round("bl_final_bell", 12 + i % 4).unwrap();
        let Some(f) = forced_index(&e) else { continue };
        if f < HAND_WINDOW {
            continue;
        }
        // the policy's window action (slot 9 = the forced card, plus slot 0)
        let a = e.action_from_window(Action::Play(vec![0, HAND_WINDOW - 1]));
        assert_eq!(a, Action::Play(vec![0, f]));
        e.step(&a).expect("the (possibly overridden) play is legal");
        // one hand was played (the round may be cleared by it)
        assert_eq!(e.game.hands_played_this_round, 1);
        played += 1;
    }
    assert!(played >= 5, "only {played} Bell-far states reached");
}

#[test]
fn identity_for_hands_inside_the_window() {
    // <= 10 cards: no permutation whatever the forced slot is, the masks are
    // the engine's own.
    for i in 0..60 {
        let e = bell_env(&format!("BELLI{i:03}"), 8 + i % 3);
        assert!(e.game.hand.len() <= HAND_WINDOW);
        assert!(e.hand_perm().is_identity());
        assert_eq!(e.obs_masks(), e.masks());
    }
    assert_eq!(HandPerm::IDENTITY.map(5), 5);
}

#[test]
fn cards_beyond_the_window_stay_visible_but_unaddressable() {
    // documented limit: with 13 cards, tokens 10..12 are present but no subset
    // row names them (outside the Bell case).
    let mut e = EnvCore::new(cfg());
    e.reset("WINDOWLIM");
    e.game.hand_size = 13;
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.hand.len(), 13);
    let o = e.obs();
    for k in 0..13 {
        assert_eq!(o.hand[k * F_CARD + C_PRESENT], 1.0, "token {k} present");
    }
    assert_eq!(o.hand[13 * F_CARD + C_PRESENT], 0.0);
    assert!(SUBSETS.iter().all(|s| s.to_vec().iter().all(|&p| p < HAND_WINDOW)));
    let m = e.obs_masks();
    assert!(m.card[..13].iter().all(|&b| b));
    // g_pv / sub_play rows only ever name window slots (checked by the table)
    assert_eq!(o.sub_play.len(), N_SUB * F_SUB_PLAY);
}

// ---------------------------------------------------------------------------
// D4: hidden cards, hands of 9-13 cards
// ---------------------------------------------------------------------------

fn same_obs(a: &balatro_env::core::Obs, b: &balatro_env::core::Obs) -> Result<(), String> {
    macro_rules! eq {
        ($($f:ident),*) => {$(
            let (x, y) = (&a.$f, &b.$f);
            if x.len() != y.len() || x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()) {
                return Err(stringify!($f).to_string());
            }
        )*};
    }
    eq!(hand, jokers, consumables, shop, pack, pack_effect, deck_remaining, deck_aux, deck_mods, global,
        sub_play, g_pv, shop_x, pack_x, jokers_x, g_x);
    if a.jokers_id != b.jokers_id || a.consumables_id != b.consumables_id || a.shop_id != b.shop_id
        || a.pack_id != b.pack_id || a.global_ids != b.global_ids {
        return Err("ids".into());
    }
    Ok(())
}

#[test]
fn hidden_card_identities_do_not_reach_the_observation_in_big_hands() {
    use balatro_engine::card::Enhancement;
    let flip = ["bl_house", "bl_wheel", "bl_fish", "bl_mark"];
    let (mut states, mut with_fd, mut shown_inert, mut withheld_matters, mut rows_shown_big) = (0, 0, 0, 0, 0);
    for i in 0..400usize {
        let boss = flip[i % 4];
        let hand_size = 9 + (i / 4) % 5; // 9..13
        let variant = (i / 20) % 4; // 0 plain, 1 held-card joker, 2 Steel in the deck, 3 Raised Fist
        let e = boss_env(&format!("HID{i:04}"), boss, hand_size, |g| match variant {
            1 => g.debug_add_joker("j_mime", None),
            2 => {
                for c in g.deck.cards.iter_mut().take(14) {
                    c.enhancement = Enhancement::Steel;
                }
            }
            3 => g.debug_add_joker("j_raised_fist", None),
            _ => {}
        });
        // the boss flipped something this round (The House: the whole first hand)
        let n_fd = e.game.hand.iter().filter(|c| c.face_down).count();
        states += 1;
        if n_fd == 0 {
            continue;
        }
        with_fd += 1;
        let o = e.obs();
        // identity of every hidden card (and the draw-pile order) resampled:
        // the observation, preview rows included, must not move a bit.
        for k in 0..6u64 {
            let mut w = e.clone();
            w.game.determinize(0x9E37_79B9 ^ (i as u64 * 31 + k));
            assert_eq!(w.game.face_down_hand_slots(), e.game.face_down_hand_slots());
            same_obs(&o, &w.obs()).unwrap_or_else(|f| panic!("{boss} hand {hand_size} variant {variant}: {f} moved under determinize {k}"));
        }
        let matters = variant != 0 || e.game.deck.cards.iter().chain(&e.game.hand).chain(&e.game.discard_pile)
            .any(|c| c.enhancement == Enhancement::Steel);
        let shown = o.sub_play.chunks(F_SUB_PLAY).filter(|r| r[SP_OK] == 1.0).count();
        if matters {
            // a hidden card could change the score: every row is withheld
            assert_eq!(shown, 0, "{boss} variant {variant}: a held hidden card could matter, yet {shown} rows shown");
            assert_eq!(o.g_pv[PV_VALID], 0.0);
            withheld_matters += 1;
        } else if hand_size > 8 {
            // inert hidden cards leave the plays that avoid them visible, including
            // rows over slots 8 and 9 (when those slots hold face-up cards)
            if shown > 0 {
                shown_inert += 1;
                assert_eq!(o.g_pv[PV_VALID], 1.0);
            }
            rows_shown_big += o.sub_play.chunks(F_SUB_PLAY).skip(N_SUB_BASE).filter(|r| r[SP_OK] == 1.0).count();
        }
    }
    println!(
        "{states} states, {with_fd} with a face-down card: withheld (could matter) {withheld_matters},          shown with an inert hidden card {shown_inert} ({rows_shown_big} window rows over slots 8-9)"
    );
    assert!(with_fd > 100 && withheld_matters > 30 && shown_inert > 30, "{with_fd} {withheld_matters} {shown_inert}");
    assert!(rows_shown_big > 100);
}
