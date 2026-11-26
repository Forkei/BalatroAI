//! Observation v4 (docs/V4_DESIGN.md section 3): fidelity, fairness and
//! behaviour tests for the appended fields, the leak closure, the skip mask and
//! the move budget.
//!
//! * `sub_play` / `g_pv` equal an independent recomputation from
//!   `Game::preview_subsets` / `preview_play` on >= 5000 SelectingHand states;
//! * every obs field (v3 and v4) is invariant under `Game::determinize` on
//!   >= 10000 random states (all decks, stakes 1 and 8, face-down bosses,
//!   post-boss shops and packs);
//! * leak tests: states identical in everything the player can see but
//!   differing in hidden information give byte-identical v4 observations;
//! * Loyalty Card display vs the engine's own X4 trigger, stickers, g_x, payout.

use balatro_engine::game::{BlindKind, BlindState, State};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::preview::{PlayPreview, PreviewMode, SUBSETS};
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, skip_tag_modeled, Action, EnvConfig, EnvCore, Obs, UnlockMode};
use balatro_env::spec::*;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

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
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const FACE_DOWN_BOSSES: [&str; 4] = ["bl_fish", "bl_house", "bl_mark", "bl_wheel"];
const ANY_BOSSES: [&str; 10] = [
    "bl_fish", "bl_house", "bl_mark", "bl_wheel", "bl_hook", "bl_eye", "bl_mouth", "bl_tooth",
    "bl_ox", "bl_psychic",
];

fn cfg_for(ep: u64, version: u8, boss_pool: &[&str]) -> EnvConfig {
    let mut cfg = EnvConfig::default().with_obs_version(version);
    cfg.deck = (ep % 15) as u8;
    cfg.stake = if (ep / 15) % 2 == 0 { 1 } else { 8 };
    cfg.unlock_mode = if ep % 3 == 0 { UnlockMode::Full } else { UnlockMode::Random };
    cfg.max_steps = 600;
    if ep % 3 == 1 && !boss_pool.is_empty() {
        cfg.force_boss = Some(boss_pool[(ep / 3) as usize % boss_pool.len()].to_string());
    }
    cfg
}

/// One policy step: sensible-ish plays (with a "cheat" that lowers the round
/// score needed so antes advance fast and post-boss shops/packs are common) and
/// weighted random legal actions elsewhere.
fn step_policy(e: &mut EnvCore, rng: &mut Rng) -> bool {
    if e.done {
        return false;
    }
    let state = e.game.state;
    if state == State::SelectingHand && rng.unit() < 0.30 {
        if let Some(b) = e.game.blind.as_ref() {
            e.game.chips = (b.chips - 1.0).max(0.0);
        }
    }
    let legal = e.legal_actions();
    if legal.is_empty() {
        return false;
    }
    let a = match state {
        State::SelectingHand if rng.unit() < 0.7 => {
            let (subset, _est) = solver::best_play(&e.game.hand, &e.game.levels, e.game.eval_ctx());
            let a = Action::Play(subset);
            if e.validate(&a).is_ok() {
                a
            } else {
                legal[rng.below(legal.len())].clone()
            }
        }
        State::BlindSelect => {
            if rng.unit() < 0.1 && legal.contains(&Action::SkipBlind) {
                Action::SkipBlind
            } else {
                Action::SelectBlind
            }
        }
        State::RoundEval => Action::CashOut,
        _ => {
            let w = |a: &Action| -> f64 {
                match (state, a) {
                    (State::Shop, Action::EndShop) => 1.5,
                    (State::Shop, Action::Buy(_)) => 10.0,
                    (State::Shop, Action::OpenPack(_)) => 7.0,
                    (State::Shop, Action::Reroll) => 1.0,
                    (State::Shop, Action::BuyAndUse(_)) => 2.0,
                    (State::PackOpen, Action::PickPackCard(..)) => 5.0,
                    (State::PackOpen, Action::SkipPack) => 0.7,
                    (_, Action::SellJoker(_) | Action::SellConsumable(_)) => 0.1,
                    (_, Action::MoveJoker(..)) => 0.05,
                    (State::SelectingHand, Action::Play(_)) => 0.02,
                    (State::SelectingHand, Action::Discard(_)) => 0.02,
                    _ => 0.3,
                }
            };
            let total: f64 = legal.iter().map(w).sum();
            let mut t = rng.unit() * total;
            let mut pick = legal.last().unwrap().clone();
            for a in &legal {
                t -= w(a);
                if t <= 0.0 {
                    pick = a.clone();
                    break;
                }
            }
            pick
        }
    };
    e.step(&a).expect("legal action rejected");
    true
}

/// Walk one episode; `visit` sees every state BEFORE the action.
fn walk(cfg: EnvConfig, seed: u64, max_steps: usize, mut visit: impl FnMut(&mut EnvCore, &mut Rng)) {
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(seed));
    let mut rng = Rng(seed ^ 0xA5A5_5A5A_1234_4321);
    for _ in 0..max_steps {
        if e.done {
            break;
        }
        visit(&mut e, &mut rng);
        if !step_policy(&mut e, &mut rng) {
            break;
        }
    }
}

type FieldBits = Vec<(&'static str, Vec<u64>)>;

fn f(v: &[f32]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits() as u64).collect()
}
fn i(v: &[i64]) -> Vec<u64> {
    v.iter().map(|&x| x as u64).collect()
}

fn v3_fields(o: &Obs) -> FieldBits {
    vec![
        ("hand", f(&o.hand)),
        ("jokers_id", i(&o.jokers_id)),
        ("jokers", f(&o.jokers)),
        ("consumables_id", i(&o.consumables_id)),
        ("consumables", f(&o.consumables)),
        ("shop_id", i(&o.shop_id)),
        ("shop", f(&o.shop)),
        ("pack_id", i(&o.pack_id)),
        ("pack", f(&o.pack)),
        ("pack_effect", f(&o.pack_effect)),
        ("deck_remaining", f(&o.deck_remaining)),
        ("deck_aux", f(&o.deck_aux)),
        ("deck_mods", f(&o.deck_mods)),
        ("global", f(&o.global)),
        ("global_ids", i(&o.global_ids)),
    ]
}

fn v4_fields(o: &Obs) -> FieldBits {
    vec![
        ("sub_play", f(&o.sub_play)),
        ("g_pv", f(&o.g_pv)),
        ("shop_x", f(&o.shop_x)),
        ("pack_x", f(&o.pack_x)),
        ("jokers_x", f(&o.jokers_x)),
        ("g_x", f(&o.g_x)),
    ]
}

fn all_fields(o: &Obs) -> FieldBits {
    let mut v = v3_fields(o);
    v.extend(v4_fields(o));
    v
}

/// Names of the fields that differ.
fn diff(a: &FieldBits, b: &FieldBits) -> Vec<&'static str> {
    a.iter().zip(b).filter(|(x, y)| x.1 != y.1).map(|(x, _)| x.0).collect()
}

// ---------------------------------------------------------------------------
// v3 is untouched
// ---------------------------------------------------------------------------

#[test]
fn v3_new_fields_are_all_zero_and_no_behaviour_change() {
    let mut n = 0usize;
    for ep in 0..24u64 {
        walk(cfg_for(ep, 3, &ANY_BOSSES), 100 + ep, 300, |e, _| {
            let o = e.obs();
            for (name, bits) in v4_fields(&o) {
                assert!(bits.iter().all(|&b| b == 0), "v3 obs has non-zero {name}");
            }
            // v3 defaults: unlimited move budget, no skip mask.
            assert_eq!(e.config.move_budget, -1);
            assert!(!e.config.mask_unmodeled_skips);
            n += 1;
        });
    }
    assert!(n > 1000);
}

// ---------------------------------------------------------------------------
// sub_play / g_pv against an independent recomputation
// ---------------------------------------------------------------------------

/// Independent statement of "a hidden held card could change the score" (no
/// engine code): a non-debuffed joker that reads held cards is owned, or a Steel
/// card exists anywhere in the deck (draw pile + hand + discard pile).
fn hidden_could_matter(g: &balatro_engine::game::Game) -> bool {
    const HELD_READERS: [&str; 6] =
        ["j_mime", "j_shoot_the_moon", "j_baron", "j_reserved_parking", "j_raised_fist", "j_blackboard"];
    g.jokers.iter().any(|j| !j.debuff && HELD_READERS.contains(&j.kind.key()))
        || g.deck
            .cards
            .iter()
            .chain(g.hand.iter())
            .chain(g.discard_pile.iter())
            .any(|c| c.enhancement == balatro_engine::card::Enhancement::Steel)
}

/// `hidden_held`: a face-down card stays in hand and the rule in force says it
/// withholds the preview.
fn expect_row(p: &PlayPreview, n_played: usize, hidden_held: bool) -> [f32; F_SUB_PLAY] {
    let mut r = [0f32; F_SUB_PLAY];
    if !p.valid || p.played_face_down || hidden_held {
        return r;
    }
    let lg = |x: f64| ((1.0 + x.max(0.0)).log2() / 16.0) as f32;
    let d = p.dollars - p.tooth_cost;
    r[0] = 1.0;
    r[1] = p.hand.index() as f32;
    r[2] = lg(p.score);
    r[3] = lg(p.chips);
    r[4] = lg(p.mult);
    r[5] = if d == 0.0 { 0.0 } else { (d.signum() * (1.0 + d.abs()).log2() / 4.0) as f32 };
    r[6] = p.scoring_mask.count_ones() as f32 / 5.0;
    r[7] = n_played as f32 / 5.0;
    r[8] = p.clears_blind as u8 as f32;
    r[9] = p.debuffed_hand as u8 as f32;
    r[10] = p.luck_dependent as u8 as f32;
    r[11] = p.ox_zeroes_dollars as u8 as f32;
    r
}

#[test]
fn sub_play_matches_independent_recomputation_5000_states() {
    let mut hand_states = 0usize;
    let mut face_down_states = 0usize;
    let mut fd_matters_states = 0usize;
    let mut fd_inert_states = 0usize;
    let mut shown_with_inert_hidden = 0usize;
    let mut zeroed_outside = 0usize;
    let mut rejected_rows = 0usize;
    let mut luck_states = 0usize;
    let mut clear_rows = 0usize;
    let mut ep = 0u64;
    while hand_states < 5200 {
        let boss_pool: &[&str] = if ep % 2 == 0 { &FACE_DOWN_BOSSES } else { &ANY_BOSSES };
        let mut cfg = cfg_for(ep, 4, boss_pool);
        cfg.max_steps = 400;
        // both face-down rules are exercised (strict = the pre-window rule)
        cfg.precise_facedown = (ep / 2) % 2 == 0;
        walk(cfg, 5000 + ep, 400, |e, rng| {
            let o = e.obs();
            let g = &e.game;
            if g.state != State::SelectingHand {
                zeroed_outside += 1;
                assert!(o.sub_play.iter().all(|&x| x == 0.0), "sub_play non-zero outside SelectingHand");
                for c in [PV_VALID, PV_BEST_L_SCORE, PV_BEST_TYPE, PV_L_REMAINING, PV_L_PACE, PV_N_CLEAR, PV_ANY_LUCK] {
                    assert_eq!(o.g_pv[c], 0.0, "g_pv[{c}] non-zero outside SelectingHand");
                }
                return;
            }
            hand_states += 1;
            let pvs = g.preview_subsets();
            assert_eq!(pvs.len(), N_SUB);
            let any_fd = g.hand.iter().any(|c| c.face_down);
            face_down_states += any_fd as usize;
            let precise = e.config.precise_facedown;
            let matters = hidden_could_matter(g);
            fd_matters_states += (any_fd && matters) as usize;
            fd_inert_states += (any_fd && !matters) as usize;
            let mut n_ok = 0u32;
            let mut best: Option<(f64, usize)> = None;
            let mut n_clear = 0u32;
            let mut any_luck = false;
            for (k, p) in pvs.iter().enumerate() {
                // the face-down card stays in hand for this play
                let held_fd = g.hand.iter().enumerate().any(|(i, c)| {
                    c.face_down && !SUBSETS[k].to_vec().contains(&i)
                });
                let hidden_held = held_fd && (!precise || matters);
                // the engine's flag agrees with the independent statement
                if p.valid {
                    assert_eq!(p.held_face_down, held_fd, "held_face_down row {k}");
                    assert_eq!(p.held_hidden_matters, held_fd && matters, "held_hidden_matters row {k}");
                }
                let want = expect_row(p, SUBSETS[k].len as usize, hidden_held);
                let got = &o.sub_play[k * F_SUB_PLAY..(k + 1) * F_SUB_PLAY];
                for c in 0..F_SUB_PLAY {
                    assert_eq!(got[c].to_bits(), want[c].to_bits(), "sub_play[{k}][{c}] state {hand_states}");
                }
                if want[0] == 1.0 {
                    n_ok += 1;
                    n_clear += p.clears_blind as u32;
                    any_luck |= p.luck_dependent;
                    rejected_rows += p.debuffed_hand as usize;
                    if best.map_or(true, |(s, _)| p.score > s) {
                        best = Some((p.score, k));
                    }
                }
                // Face-down rule: a face-down card played, or (strict rule) held, or
                // (precise rule) held while it could matter = no preview.
                if p.valid && (p.played_face_down || hidden_held) {
                    assert!(got.iter().all(|&x| x == 0.0), "face-down row not zeroed");
                    assert!(any_fd);
                }
            }
            clear_rows += n_clear as usize;
            luck_states += any_luck as usize;
            if any_fd && (!precise || matters) {
                // every subset plays the card or leaves it in hand: nothing shown
                // (precise rule: only when the hidden card could change the score)
                assert_eq!(n_ok, 0, "a hand with a face-down card must show no preview at all");
            }
            if any_fd && precise && !matters {
                shown_with_inert_hidden += (n_ok > 0) as usize;
            }
            // g_pv preview columns.
            let pv = &o.g_pv;
            assert_eq!(pv[PV_VALID], (n_ok > 0) as u8 as f32);
            if let Some((score, k)) = best {
                let lg = |x: f64| ((1.0 + x.max(0.0)).log2() / 16.0) as f32;
                assert_eq!(pv[PV_BEST_L_SCORE].to_bits(), lg(score).to_bits());
                assert_eq!(pv[PV_BEST_TYPE], pvs[k].hand.index() as f32);
                assert_eq!(pv[PV_N_CLEAR].to_bits(), (n_clear as f32 / 218.0).min(1.0).to_bits());
                assert_eq!(pv[PV_ANY_LUCK], any_luck as u8 as f32);
            }
            let bl = g.blind.as_ref().unwrap();
            let rem = (bl.chips - g.chips).max(0.0);
            let lg = |x: f64| ((1.0 + x.max(0.0)).log2() / 16.0) as f32;
            assert_eq!(pv[PV_L_REMAINING].to_bits(), lg(rem).to_bits());
            assert_eq!(pv[PV_L_PACE].to_bits(), lg(rem / g.hands_left.max(1) as f64).to_bits());
            // Spot-check the single-play API on a few subsets (independent of the
            // buffer-reusing subsets path).
            if rng.below(10) == 0 {
                for _ in 0..6 {
                    let k = rng.below(N_SUB);
                    let p1 = g.preview_play(&SUBSETS[k].to_vec(), PreviewMode::LuckFree);
                    assert_eq!(p1, pvs[k], "preview_play != preview_subsets row {k}");
                }
            }
        });
        ep += 1;
        assert!(ep < 4000, "could not generate enough hand states");
    }
    assert!(face_down_states > 200, "only {face_down_states} face-down hand states");
    assert!(fd_matters_states > 50 && fd_inert_states > 50, "{fd_matters_states} / {fd_inert_states}");
    assert!(shown_with_inert_hidden > 20, "precise rule never showed a preview: {shown_with_inert_hidden}");
    assert!(zeroed_outside > 500);
    assert!(rejected_rows > 0, "no boss-rejected row exercised");
    assert!(clear_rows > 0, "no clearing row exercised");
    assert!(luck_states > 0, "no luck-dependent state exercised");
    eprintln!(
        "sub_play check: {hand_states} hand states ({face_down_states} with face-down cards: \
         {fd_matters_states} where the hidden card could matter, {fd_inert_states} where not, of which \
         {shown_with_inert_hidden} showed a preview under the precise rule), \
         {zeroed_outside} non-hand states zero, {rejected_rows} rejected rows, {luck_states} luck states"
    );
}

#[test]
fn preview_off_keeps_pace_columns_and_zeroes_preview() {
    let mut cfg = cfg_for(2, 4, &[]);
    cfg.preview = false;
    let mut cfg_on = cfg.clone();
    cfg_on.preview = true;
    let mut checked = 0;
    for seed in 77..87u64 {
    walk(cfg.clone(), seed, 200, |e, _| {
        let o = e.obs();
        assert!(o.sub_play.iter().all(|&x| x == 0.0));
        for c in [PV_VALID, PV_BEST_L_SCORE, PV_BEST_TYPE, PV_N_CLEAR, PV_ANY_LUCK] {
            assert_eq!(o.g_pv[c], 0.0);
        }
        // The same state with preview on has identical pace/blind columns.
        let mut e2 = e.clone();
        e2.config = cfg_on.clone();
        let o2 = e2.obs();
        for c in [PV_L_REMAINING, PV_L_PACE, PV_L_REQ_SMALL, PV_L_REQ_BIG, PV_L_REQ_BOSS, PV_BOSS_KNOWN,
                  PV_L_ANTE_LEFT, PV_BLINDS_LEFT, PV_HANDS_LEFT, PV_DISCARDS_LEFT, PV_HANDS_PLAYED,
                  PV_DISCARDS_USED, PV_JOKER_MOVES] {
            assert_eq!(o.g_pv[c].to_bits(), o2.g_pv[c].to_bits(), "g_pv[{c}]");
        }
        if e.game.state == State::SelectingHand {
            // (a face-down card in hand whose identity could matter blanks every
            // row; an inert one leaves the plays that do not contain it visible,
            // but then a hand of only face-down cards still shows nothing)
            let matters = hidden_could_matter(&e.game);
            let expect_valid = e
                .game
                .preview_subsets()
                .iter()
                .any(|p| p.valid && !p.played_face_down && !(p.held_face_down && matters));
            assert_eq!(o2.g_pv[PV_VALID], expect_valid as u8 as f32);
            assert!(o.g_pv[PV_L_REMAINING] > 0.0 || e.game.chips >= e.game.blind.as_ref().unwrap().chips);
            checked += 1;
        }
    });
    }
    assert!(checked > 20, "checked {checked}");
}

// ---------------------------------------------------------------------------
// determinize invariance (every v3 and v4 field)
// ---------------------------------------------------------------------------

#[test]
fn obs_is_invariant_under_determinize_10000_states() {
    let mut states = 0usize;
    let mut face_down = 0usize;
    let mut post_boss_shop = 0usize;
    let mut post_boss_pack = 0usize;
    let mut hand_states = 0usize;
    let mut stake8 = 0usize;
    let mut decks_seen = [false; 15];
    let mut dbg_n = 0usize;
    let mut v3_viol: std::collections::BTreeMap<&'static str, usize> = Default::default();
    let mut v4_viol: std::collections::BTreeMap<&'static str, usize> = Default::default();
    let mut ep = 0u64;
    while states < 10_400 {
        let boss_pool: &[&str] = if ep % 2 == 0 { &FACE_DOWN_BOSSES } else { &ANY_BOSSES };
        for version in [4u8, 3u8] {
            if version == 3 && ep % 3 != 0 {
                continue; // v3 config: a third of the episodes (leak closure is the only difference)
            }
            let cfg = cfg_for(ep, version, boss_pool);
            let stake = cfg.stake;
            let deck = cfg.deck as usize;
            walk(cfg, 20_000 + ep, 160, |e, rng| {
                // Subsample so the walk covers many distinct states.
                if rng.below(2) == 0 {
                    return;
                }
                states += 1;
                decks_seen[deck] = true;
                stake8 += (stake == 8) as usize;
                face_down += e.game.hand.iter().any(|c| c.face_down) as usize;
                hand_states += (e.game.state == State::SelectingHand) as usize;
                if e.next_ante_hidden() {
                    post_boss_shop += (e.game.state == State::Shop) as usize;
                    post_boss_pack += (e.game.state == State::PackOpen) as usize;
                }
                let base = e.obs();
                let b3 = v3_fields(&base);
                let b4 = v4_fields(&base);
                for k in 0..3u64 {
                    let mut e2 = e.clone();
                    e2.game.determinize(rng.next() ^ (k * 0x9E37));
                    let o2 = e2.obs();
                    for name in diff(&b3, &v3_fields(&o2)) {
                        *v3_viol.entry(name).or_default() += 1;
                        if dbg_n < 6 {
                            dbg_n += 1;
                            eprintln!(
                                "v3 violation {name}: ver {version} state {:?} boss {:?} hand {} face_down {} deck {} pack {:?}",
                                e.game.state,
                                e.game.blind.as_ref().map(|b| b.key.clone()),
                                e.game.hand.len(),
                                e.game.hand.iter().filter(|c| c.face_down).count(),
                                e.game.deck.cards.len(),
                                e.game.pack.as_ref().map(|p| p.kind),
                            );
                        }
                    }
                    for name in diff(&b4, &v4_fields(&o2)) {
                        *v4_viol.entry(name).or_default() += 1;
                    }
                }
            });
        }
        ep += 1;
        assert!(ep < 6000);
    }
    eprintln!(
        "determinize invariance: {states} states ({hand_states} SelectingHand, {face_down} with face-down cards, \
         {post_boss_shop} post-boss shops, {post_boss_pack} post-boss packs, {stake8} at stake 8); \
         v3 violations {v3_viol:?}; v4 violations {v4_viol:?}"
    );
    assert!(decks_seen.iter().all(|&d| d), "not all 15 decks covered");
    assert!(face_down > 200 && post_boss_shop > 100 && post_boss_pack > 20, "coverage too thin");
    assert!(v3_viol.is_empty(), "v3 fields not determinize-invariant: {v3_viol:?}");
    assert!(v4_viol.is_empty(), "v4 fields not determinize-invariant: {v4_viol:?}");
}

// ---------------------------------------------------------------------------
// face-down: no sub_play column can tell hidden identities apart
// ---------------------------------------------------------------------------

#[test]
fn face_down_bosses_leak_nothing_through_sub_play() {
    let mut tested = 0usize;
    let mut raw_differs = 0usize;
    let mut ep = 0u64;
    while tested < 150 {
        let mut cfg = cfg_for(ep * 4 + 1, 4, &FACE_DOWN_BOSSES);
        cfg.force_boss = Some(FACE_DOWN_BOSSES[(ep % 4) as usize].to_string());
        walk(cfg, 70_000 + ep, 200, |e, rng| {
            if e.game.state != State::SelectingHand || !e.game.hand.iter().any(|c| c.face_down) {
                return;
            }
            let o_a = e.obs();
            // B: swap every face-down card's identity with a random draw-pile card
            // (the full-deck multiset, which the player knows, is unchanged; only
            // WHICH card sits in the face-down slot differs).
            let mut e_b = e.clone();
            let fd: Vec<usize> = (0..e_b.game.hand.len()).filter(|&k| e_b.game.hand[k].face_down).collect();
            for k in fd {
                if e_b.game.deck.cards.is_empty() {
                    break;
                }
                let j = rng.below(e_b.game.deck.cards.len());
                std::mem::swap(&mut e_b.game.hand[k], &mut e_b.game.deck.cards[j]);
                e_b.game.hand[k].face_down = true;
                e_b.game.deck.cards[j].face_down = false;
            }
            let o_b = e_b.obs();
            // Non-vacuity: the RAW engine preview does see the hidden cards.
            let pa = e.game.preview_subsets();
            let pb = e_b.game.preview_subsets();
            if pa.iter().zip(&pb).any(|(x, y)| x.valid && (x.score != y.score || x.chips != y.chips || x.mult != y.mult)) {
                raw_differs += 1;
            }
            for (name, (xa, xb)) in ["sub_play", "g_pv", "shop_x", "pack_x", "jokers_x", "g_x"]
                .iter()
                .zip(v4_fields(&o_a).iter().zip(v4_fields(&o_b).iter()))
            {
                let _ = name;
                // The deck fold (v3) legitimately differs when the swapped
                // identities change the pooled multiset; the v4 fields must not.
                assert_eq!(xa.1, xb.1, "v4 field {} distinguishes hidden identities", xa.0);
            }
            tested += 1;
        });
        ep += 1;
        assert!(ep < 2000, "not enough face-down states ({tested})");
    }
    assert!(raw_differs > 10, "test is vacuous: raw preview never depended on hidden cards ({raw_differs})");
    eprintln!("face-down: {tested} states, raw engine preview differed in {raw_differs}");
}

// ---------------------------------------------------------------------------
// leak closure
// ---------------------------------------------------------------------------

/// Walk until `pred` holds for a state; returns a clone of it.
fn find_state(version: u8, pred: impl Fn(&EnvCore) -> bool, boss_pool: &[&str]) -> EnvCore {
    for ep in 0..3000u64 {
        let cfg = cfg_for(ep, version, boss_pool);
        let mut found: Option<EnvCore> = None;
        walk(cfg, 90_000 + ep, 250, |e, _| {
            if found.is_none() && pred(e) {
                found = Some(e.clone());
            }
        });
        if let Some(e) = found {
            return e;
        }
    }
    panic!("no state found");
}

fn other_boss(cur: &str) -> &'static str {
    ["bl_wall", "bl_needle", "bl_water", "bl_arm"].iter().find(|b| **b != cur).copied().unwrap()
}

fn other_tag(cur: &str) -> &'static str {
    ["tag_negative", "tag_rare"].iter().find(|b| **b != cur).copied().unwrap()
}

#[test]
fn next_ante_boss_tags_hidden_in_every_post_boss_state() {
    // PackOpen entered from the post-boss shop (the v3 leak) and Shop.
    for (label, want_state) in [("shop", State::Shop), ("pack", State::PackOpen)] {
        let st = find_state(4, |e| e.next_ante_hidden() && e.game.state == want_state, &[]);
        // Agreement with Game::blind_requirements().boss_known.
        assert!(!st.game.blind_requirements().boss_known, "{label}: rule mismatch");
        let base = all_fields(&st.obs());
        assert_eq!(st.obs().global_ids[GID_BOSS], 0, "{label}: boss id visible");
        let mut alt = st.clone();
        alt.game.boss = other_boss(&alt.game.boss).to_string();
        alt.game.tag_small = other_tag(&alt.game.tag_small).to_string();
        alt.game.tag_big = other_tag(&alt.game.tag_big).to_string();
        let d = diff(&base, &all_fields(&alt.obs()));
        assert!(d.is_empty(), "{label}: v4 obs reveals hidden next-ante boss/tags via {d:?}");
        // Same states in v3 DO differ in PackOpen (the documented leak) — keeps
        // this test honest about what it closes.
        if want_state == State::PackOpen {
            let mut s3 = st.clone();
            s3.config = EnvConfig::default();
            let mut a3 = alt.clone();
            a3.config = EnvConfig::default();
            let d3 = diff(&v3_fields(&s3.obs()), &v3_fields(&a3.obs()));
            assert!(!d3.is_empty(), "v3 PackOpen no longer leaks? test premise changed");
        }
    }
    // Once the boss is legitimately shown (BlindSelect) it is visible again.
    let st = find_state(4, |e| e.game.state == State::BlindSelect && e.game.ante >= 2, &[]);
    assert_ne!(st.obs().global_ids[GID_BOSS], 0);
    let o = st.obs();
    assert!(o.global[G_TAG_SMALL..G_TAG_SMALL + 24].iter().any(|&x| x == 1.0), "tags hidden in BlindSelect");
}

#[test]
fn shop_voucher_id_only_in_shop_contexts() {
    for state in [State::RoundEval, State::BlindSelect, State::SelectingHand] {
        let st = find_state(4, |e| e.game.state == state && !e.game.voucher.is_empty(), &[]);
        let o = st.obs();
        assert_eq!(o.global_ids[GID_VOUCHER], 0, "{state:?}: voucher id visible");
        let mut alt = st.clone();
        alt.game.voucher = if alt.game.voucher == "v_overstock_norm" { "v_clearance_sale".into() } else { "v_overstock_norm".into() };
        assert!(diff(&all_fields(&o), &all_fields(&alt.obs())).is_empty(), "{state:?}: voucher leaks");
        // v3 shows it (the pre-existing behaviour v4 closes).
        let mut s3 = st.clone();
        s3.config = EnvConfig::default();
        assert_ne!(s3.obs().global_ids[GID_VOUCHER], 0);
    }
    for state in [State::Shop, State::PackOpen] {
        let st = find_state(4, |e| e.game.state == state && !e.game.voucher.is_empty(), &[]);
        assert_ne!(st.obs().global_ids[GID_VOUCHER], 0, "{state:?}: voucher id must be shown in the shop");
    }
}

#[test]
fn hidden_deck_order_rng_and_unopened_shop_do_not_leak() {
    let mut checked = 0usize;
    let mut states_seen = std::collections::BTreeSet::new();
    for ep in 0..40u64 {
        let cfg = cfg_for(ep, 4, if ep % 2 == 0 { &FACE_DOWN_BOSSES } else { &ANY_BOSSES });
        walk(cfg, 130_000 + ep, 150, |e, rng| {
            let base = all_fields(&e.obs());
            let mut alt = e.clone();
            // hidden: draw-pile order, the RNG streams, the not-yet-generated shop.
            alt.game.deck.cards.reverse();
            alt.game.rng.reseed_for_determinization(rng.next());
            if matches!(alt.game.state, State::RoundEval | State::SelectingHand | State::BlindSelect) {
                alt.game.shop = None;
            }
            let d = diff(&base, &all_fields(&alt.obs()));
            assert!(d.is_empty(), "state {:?}: obs depends on hidden info via {d:?}", e.game.state);
            states_seen.insert(format!("{:?}", e.game.state));
            checked += 1;
        });
    }
    assert!(checked > 1500);
    assert!(states_seen.len() >= 5, "{states_seen:?}");
}

// ---------------------------------------------------------------------------
// skip mask, move budget
// ---------------------------------------------------------------------------

#[test]
fn skip_blind_masked_for_unmodeled_tags() {
    let st = find_state(4, |e| e.game.state == State::BlindSelect && e.blind_on_deck() == BlindKind::Small, &[]);
    // Every real tag is modeled by the engine since the tag pass; a key the
    // engine does not know stands in for "unmodeled".
    let all: Vec<(String, bool)> = balatro_engine::game::MODELED_TAGS
        .iter()
        .map(|t| (t.to_string(), true))
        .chain([("tag_not_in_the_engine".to_string(), false)])
        .collect();
    assert_eq!(all.len(), 25);
    for (tag, modeled) in all.iter().map(|(t, m)| (t.as_str(), *m)) {
        assert_eq!(skip_tag_modeled(tag), modeled, "{tag}");
        let mut e = st.clone();
        e.game.tag_small = tag.to_string();
        assert_eq!(e.masks().action_type[A_SKIP_BLIND], modeled, "v4 skip mask for {tag}");
        assert_eq!(e.legal_actions().contains(&Action::SkipBlind), modeled);
        assert_eq!(e.validate(&Action::SkipBlind).is_ok(), modeled);
        // v3 never masks; an explicit config key enables it in v3 too.
        let mut e3 = e.clone();
        e3.config = EnvConfig::default();
        assert!(e3.masks().action_type[A_SKIP_BLIND]);
        e3.config.mask_unmodeled_skips = true;
        assert_eq!(e3.masks().action_type[A_SKIP_BLIND], modeled);
        // ... and v4 with the key off behaves like v3.
        let mut e4 = e.clone();
        e4.config.mask_unmodeled_skips = false;
        assert!(e4.masks().action_type[A_SKIP_BLIND]);
    }
    // The Big blind's offer is tag_big; the Boss can never be skipped.
    let mut e = st.clone();
    e.game.tag_small = "tag_skip".into();
    e.game.tag_big = "tag_not_in_the_engine".into();
    e.game.blind_states = [BlindState::Skipped, BlindState::Select, BlindState::Upcoming];
    assert_eq!(e.blind_on_deck(), BlindKind::Big);
    assert!(!e.masks().action_type[A_SKIP_BLIND]);
    e.game.tag_big = "tag_skip".into();
    assert!(e.masks().action_type[A_SKIP_BLIND]);
}

fn env_with_jokers(cfg: EnvConfig, seed: u64, jokers: &[&str]) -> EnvCore {
    let mut e = EnvCore::new(cfg);
    e.reset(&seed_from_int(seed));
    let keys: Vec<String> = jokers.iter().map(|s| s.to_string()).collect();
    e.set_jokers(&keys).unwrap();
    e
}

#[test]
fn move_budget_masks_after_n_consecutive_moves() {
    for (budget, n_ok) in [(3i32, 3usize), (1, 1), (0, 0), (-1, 6)] {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.move_budget = budget;
        let mut e = env_with_jokers(cfg, 5, &["j_joker", "j_greedy_joker", "j_lusty_joker"]);
        assert_eq!(e.game.state, State::BlindSelect);
        let mut done = 0;
        for k in 0..n_ok {
            let m = e.masks();
            assert!(m.action_type[A_MOVE_JOKER], "budget {budget}: move {k} should be legal");
            assert!(m.joker_move[0]);
            e.step(&Action::MoveJoker(0, 2)).unwrap();
            done += 1;
            assert_eq!(e.joker_moves as usize, done);
            assert_eq!(e.obs().g_pv[PV_JOKER_MOVES], done as f32 / 4.0);
        }
        let m = e.masks();
        if budget >= 0 {
            assert!(!m.action_type[A_MOVE_JOKER], "budget {budget}: move must be masked after {n_ok}");
            assert!(m.joker_move.iter().all(|&b| !b));
            assert!(e.validate(&Action::MoveJoker(0, 1)).is_err());
            assert!(!e.legal_actions().iter().any(|a| matches!(a, Action::MoveJoker(..))));
            // A clone carries the counter (clone_state/restore_state semantics).
            let c = e.clone();
            assert_eq!(c.joker_moves, e.joker_moves);
            assert!(!c.masks().action_type[A_MOVE_JOKER]);
            // Any other action resets it.
            e.step(&Action::SelectBlind).unwrap();
            assert_eq!(e.joker_moves, 0);
            assert_eq!(e.obs().g_pv[PV_JOKER_MOVES], 0.0);
            if budget > 0 {
                assert!(e.masks().action_type[A_MOVE_JOKER], "counter reset must re-enable moves");
            } else {
                assert!(!e.masks().action_type[A_MOVE_JOKER], "budget 0: always illegal");
            }
        } else {
            assert!(m.action_type[A_MOVE_JOKER], "negative budget = unlimited");
        }
    }
    // reset clears the counter.
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.move_budget = 2;
    let mut e = env_with_jokers(cfg, 6, &["j_joker", "j_greedy_joker"]);
    e.step(&Action::MoveJoker(0, 1)).unwrap();
    assert_eq!(e.joker_moves, 1);
    e.reset(&seed_from_int(9));
    assert_eq!(e.joker_moves, 0);
}

// ---------------------------------------------------------------------------
// jokers_x
// ---------------------------------------------------------------------------

/// Put a fresh env in SelectingHand with a huge wall and plenty of hands.
fn hand_env(jokers: &[&str], seed: u64) -> EnvCore {
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.max_steps = 100_000;
    let mut e = env_with_jokers(cfg, seed, jokers);
    e.step(&Action::SelectBlind).unwrap();
    e.game.blind.as_mut().unwrap().chips = 1e30;
    e.game.hands_left = 50;
    e
}

#[test]
fn loyalty_display_is_zero_exactly_before_the_x4_hand() {
    let mut e = hand_env(&["j_loyalty_card"], 11);
    let mut fired = Vec::new();
    for hand_no in 0..16usize {
        let o = e.obs();
        let shown = (o.jokers_x[JX_LOYALTY] * 6.0).round() as i64;
        // Does the engine's own scoring apply the X4 on the NEXT hand? Compare the
        // luck-free preview of a play with the same state minus the joker.
        let with = e.game.preview_play(&[0], PreviewMode::LuckFree);
        let mut bare = e.game.clone();
        bare.jokers.clear();
        bare.joker_meta.clear();
        let without = bare.preview_play(&[0], PreviewMode::LuckFree);
        let ratio_mult = with.mult / without.mult;
        let x4 = (ratio_mult - 4.0).abs() < 1e-9;
        assert!(x4 || (ratio_mult - 1.0).abs() < 1e-9, "unexpected loyalty ratio {ratio_mult}");
        assert_eq!(x4, shown == 0, "hand {hand_no}: display {shown} but X4 fires = {x4}");
        fired.push(x4);
        // And the real play agrees with the preview (no luck here).
        let before = e.game.chips;
        let hand_before = e.game.hands_played_total;
        e.step(&Action::Play(vec![0])).unwrap();
        assert_eq!(e.game.hands_played_total, hand_before + 1);
        assert_eq!(e.game.chips - before, with.score, "hand {hand_no}: real score != preview");
        // refill hand for the next preview (discard pile recycles; play continues)
        assert_eq!(e.game.state, State::SelectingHand);
    }
    // Fires on hands 6 and 12 (1-based), i.e. every 6th hand (every = 5 -> period 6).
    let idx: Vec<usize> = fired.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i).collect();
    assert_eq!(idx, vec![5, 11], "X4 hands: {idx:?}");
    // Creation value: 5 remaining -> 5/6.
    let e0 = hand_env(&["j_loyalty_card"], 12);
    assert_eq!(e0.obs().jokers_x[JX_LOYALTY].to_bits(), (5.0f32 / 6.0).to_bits());
}

#[test]
fn joker_x_state_invisible_todo_blueprint_tally() {
    // Invisible Joker: rounds held and ready flag.
    let mut e = hand_env(&["j_invisible", "j_todo_list", "j_blueprint", "j_joker", "j_brainstorm"], 21);
    e.game.jokers[0].invis_rounds = 1;
    let o = e.obs();
    assert_eq!(o.jokers_x[JX_INVIS_ROUNDS], 0.5);
    assert_eq!(o.jokers_x[JX_INVIS_READY], 0.0);
    e.game.jokers[0].invis_rounds = 2;
    let o = e.obs();
    assert_eq!(o.jokers_x[JX_INVIS_ROUNDS], 1.0);
    assert_eq!(o.jokers_x[JX_INVIS_READY], 1.0);
    // To Do List: target hand type index + 1, / 12 (the engine models the hand).
    e.game.jokers[1].to_do_hand = Some(HAND_TYPES[2]);
    let o = e.obs();
    assert_eq!(o.jokers_x[F_JOKER_X + JX_TODO_HAND], (HAND_TYPES[2].index() + 1) as f32 / 12.0);
    e.game.jokers[1].to_do_hand = None;
    assert_eq!(e.obs().jokers_x[F_JOKER_X + JX_TODO_HAND], 0.0);
    // Blueprint (slot 2) copies the card to its right (slot 3: j_joker, compatible);
    // Brainstorm (slot 4) copies slot 0 (Invisible: not blueprint-compatible).
    let o = e.obs();
    assert_eq!(o.jokers_x[2 * F_JOKER_X + JX_COPY_COMPAT], 1.0);
    assert_eq!(o.jokers_x[4 * F_JOKER_X + JX_COPY_COMPAT], 0.0);
    // A last-slot Blueprint has no target: incompatible.
    let e2 = hand_env(&["j_joker", "j_blueprint"], 22);
    assert_eq!(e2.obs().jokers_x[F_JOKER_X + JX_COPY_COMPAT], 0.0);
    // Non-state jokers get all-zero rows.
    let o = e.obs();
    assert!(o.jokers_x[3 * F_JOKER_X..4 * F_JOKER_X].iter().all(|&x| x == 0.0));
    // Tallies: Steel Joker counts steel cards in the whole deck.
    let mut e3 = hand_env(&["j_steel_joker", "j_drivers_license"], 23);
    let n_steel_before = (e3.obs().jokers_x[JX_TALLY] * 16.0).round() as usize;
    assert_eq!(n_steel_before, 0);
    e3.game.deck.cards[0].enhancement = balatro_engine::card::Enhancement::Steel;
    e3.game.deck.cards[1].enhancement = balatro_engine::card::Enhancement::Steel;
    e3.game.deck.cards[2].enhancement = balatro_engine::card::Enhancement::Bonus;
    let o = e3.obs();
    assert_eq!((o.jokers_x[JX_TALLY] * 16.0).round() as usize, 2);
    assert_eq!((o.jokers_x[F_JOKER_X + JX_TALLY] * 16.0).round() as usize, 3);
}

// ---------------------------------------------------------------------------
// shop / pack stickers
// ---------------------------------------------------------------------------

#[test]
fn shop_and_pack_stickers_match_generated_cards() {
    use balatro_engine::item_gen::center_set;
    let mut seen_e = 0;
    let mut seen_p = 0;
    let mut seen_r = 0;
    let mut pack_jokers = 0;
    for ep in 0..40u64 {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.stake = 8;
        cfg.deck = (ep % 15) as u8;
        cfg.unlock_mode = UnlockMode::Full;
        walk(cfg, 140_000 + ep, 120, |e, _| {
            let o = e.obs();
            if let Some(shop) = &e.game.shop {
                for (k, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
                    let r = &o.shop_x[k * F_SHOP_X..(k + 1) * F_SHOP_X];
                    if center_set(&c.center_key) == Some("Joker") {
                        assert_eq!(r[SX_ETERNAL], c.eternal as u8 as f32);
                        assert_eq!(r[SX_PERISHABLE], c.perishable as u8 as f32);
                        assert_eq!(r[SX_RENTAL], c.rental as u8 as f32);
                        assert_eq!(r[3], 0.0);
                        seen_e += c.eternal as usize;
                        seen_p += c.perishable as usize;
                        seen_r += c.rental as usize;
                    } else {
                        assert!(r.iter().all(|&x| x == 0.0), "non-joker row has stickers");
                    }
                }
                for k in SHOP_VOUCHER_ROW..N_SHOP {
                    assert!(o.shop_x[k * F_SHOP_X..(k + 1) * F_SHOP_X].iter().all(|&x| x == 0.0));
                }
            } else {
                assert!(o.shop_x.iter().all(|&x| x == 0.0));
            }
            if let Some(p) = &e.game.pack {
                for (k, it) in p.cards.iter().take(MAX_PACK).enumerate() {
                    let r = &o.pack_x[k * F_SHOP_X..(k + 1) * F_SHOP_X];
                    if center_set(&it.card.center_key) == Some("Joker") {
                        pack_jokers += 1;
                        assert_eq!(r[SX_ETERNAL], it.card.eternal as u8 as f32);
                        assert_eq!(r[SX_PERISHABLE], it.card.perishable as u8 as f32);
                        assert_eq!(r[SX_RENTAL], it.card.rental as u8 as f32);
                    } else {
                        assert!(r.iter().all(|&x| x == 0.0));
                    }
                }
            } else {
                assert!(o.pack_x.iter().all(|&x| x == 0.0));
            }
        });
    }
    assert!(seen_e > 0 && seen_p > 0 && seen_r > 0, "stickers e{seen_e} p{seen_p} r{seen_r}");
    assert!(pack_jokers > 0, "no Buffoon pack joker seen");
    // Stake 1: no stickers anywhere.
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.unlock_mode = UnlockMode::Full;
    walk(cfg, 141_000, 200, |e, _| {
        let o = e.obs();
        assert!(o.shop_x.iter().all(|&x| x == 0.0) && o.pack_x.iter().all(|&x| x == 0.0));
    });
}

// ---------------------------------------------------------------------------
// g_x
// ---------------------------------------------------------------------------

#[test]
fn g_x_stake_block_targets_and_economy() {
    for stake in 1..=8u8 {
        let mut cfg = EnvConfig::default().with_obs_version(4);
        cfg.stake = stake;
        let e = env_with_jokers(cfg, 31, &[]);
        let x = e.obs().g_x;
        for k in 0..8 {
            assert_eq!(x[GX_STAKE + k], (k + 1 == stake as usize) as u8 as f32, "stake {stake}");
        }
        assert_eq!(x[GX_ETERNAL_ON], (stake >= 4) as u8 as f32);
        assert_eq!(x[GX_PERISHABLE_ON], (stake >= 7) as u8 as f32);
        assert_eq!(x[GX_RENTAL_ON], (stake >= 8) as u8 as f32);
        assert_eq!(x[GX_SMALL_NO_PAY], (stake >= 2) as u8 as f32);
        assert_eq!(x[GX_ONE_LESS_DISCARD], (stake >= 5) as u8 as f32);
        // Consistent with the engine: Blue stake really has one fewer discard,
        // Red+ the Small blind pays 0.
        let mut e2 = e.clone();
        e2.step(&Action::SelectBlind).unwrap();
        // Red deck: 3 base + 1; Blue stake and above: -1.
        assert_eq!(e2.game.discards_left, 4 - (stake >= 5) as u32, "stake {stake} discards");
        assert_eq!(e2.game.blind.as_ref().unwrap().dollars == 0.0, stake >= 2);
    }
    // Roll targets appear only with the joker owned/offered; values match the game.
    let mut cfg = EnvConfig::default().with_obs_version(4);
    cfg.unlock_mode = UnlockMode::Full;
    let mut e = env_with_jokers(cfg, 32, &[]);
    assert!(e.obs().g_x[GX_IDOL_RANK..=GX_CASTLE_SUIT].iter().all(|&x| x == 0.0));
    e.set_jokers(&["j_idol".into(), "j_mail".into(), "j_ancient".into(), "j_castle".into()]).unwrap();
    let x = e.obs().g_x;
    let (rank, suit) = e.game.idol_card.unwrap();
    assert_eq!(x[GX_IDOL_RANK], (rank - 1) as f32 / 13.0);
    assert_eq!(x[GX_IDOL_SUIT], (balatro_env::core::suit_index(suit) + 1) as f32 / 4.0);
    assert_eq!(x[GX_MAIL_RANK], (e.game.mail_rank_id.unwrap() - 1) as f32 / 13.0);
    assert_eq!(x[GX_ANCIENT_SUIT], (balatro_env::core::suit_index(e.game.ancient_suit.unwrap()) + 1) as f32 / 4.0);
    assert_eq!(x[GX_CASTLE_SUIT], (balatro_env::core::suit_index(e.game.castle_suit.unwrap()) + 1) as f32 / 4.0);
    // Interest geometry.
    let mut e = env_with_jokers(EnvConfig::default().with_obs_version(4), 33, &[]);
    for (d, to_next, above) in [(0.0, 1.0f32, 0.0f32), (4.0, 0.2, 0.0), (5.0, 1.0, 0.0), (13.0, 0.4, 0.0), (24.0, 0.2, 0.0), (25.0, 0.0, 0.0), (50.0, 0.0, 1.0), (30.0, 0.0, 0.2)] {
        e.game.dollars = d;
        let x = e.obs().g_x;
        assert!((x[GX_TO_INTEREST] - to_next).abs() < 1e-6, "dollars {d}: to_next {} want {to_next}", x[GX_TO_INTEREST]);
        assert!((x[GX_ABOVE_CAP] - above).abs() < 1e-6, "dollars {d}: above {}", x[GX_ABOVE_CAP]);
    }
    // Rental upkeep.
    e.game.dollars = 20.0;
    let keys: Vec<String> = ["j_joker", "j_greedy_joker"].iter().map(|s| s.to_string()).collect();
    e.set_jokers(&keys).unwrap();
    e.game.jokers[0].rental = true;
    e.game.jokers[1].rental = true;
    assert!((e.obs().g_x[GX_RENT_DUE] - 0.6).abs() < 1e-6);
}

/// The projected payout must equal what the engine really pays when the next
/// play clears the blind (cases where the play itself moves no money).
#[test]
fn projected_payout_matches_engine_round_eval() {
    let mut compared = 0usize;
    let mut nonzero_joker_bonus = 0usize;
    for ep in 0..120u64 {
        let mut cfg = cfg_for(ep, 4, &[]);
        cfg.stake = 1 + (ep % 8) as u8;
        walk(cfg, 150_000 + ep, 200, |e, rng| {
            if e.game.state != State::SelectingHand || rng.below(3) != 0 {
                return;
            }
            let g = &e.game;
            let bl = g.blind.as_ref().unwrap();
            // Gold held cards / seals change the base mid-play: skip those states.
            if g.hand.iter().any(|c| c.enhancement == balatro_engine::card::Enhancement::Gold || c.seal.is_some()) {
                return;
            }
            let x = e.obs().g_x[GX_PAYOUT];
            let projected = (2f64.powf(x as f64 * 8.0) - 1.0).round();
            // Clone and clear the blind with the best play; money moved by the play
            // itself (dollars jokers, Tooth...) invalidates the comparison.
            let mut c = e.clone();
            c.game.chips = (bl.chips - 1.0).max(0.0);
            let (subset, _) = solver::best_play(&c.game.hand, &c.game.levels, c.game.eval_ctx());
            let pv = c.game.preview_play(&subset, PreviewMode::LuckFree);
            if !pv.valid || pv.dollars != 0.0 || pv.tooth_cost != 0.0 || pv.luck_dependent || pv.score < 1.0 {
                return;
            }
            let before = c.game.dollars;
            if c.step(&Action::Play(subset)).is_err() || c.game.state != State::RoundEval {
                return;
            }
            if c.game.dollars != before {
                return;
            }
            let actual = c.game.round_eval_dollars;
            // After the play the engine decremented hands_left exactly like the
            // projection assumed.
            assert_eq!(projected, actual.round(), "projected {projected} vs engine {actual} (stake {}, jokers {})", e.game.stake, e.game.jokers.len());
            nonzero_joker_bonus += (actual > 8.0) as usize;
            compared += 1;
        });
    }
    assert!(compared > 150, "only {compared} payouts compared");
    eprintln!("payout: {compared} projections equal the engine ({nonzero_joker_bonus} with big payouts)");
}

/// Clear the blind of `c` (SelectingHand) with the solver's best play, avoiding
/// any play that moves money by itself. Returns the engine's `round_eval_dollars`
/// when the comparison is clean.
fn clear_and_read_payout(c: &mut EnvCore, skip_slots: &[usize], expected_delta: f64) -> Option<f64> {
    let bl = c.game.blind.as_ref()?;
    c.game.chips = (bl.chips - 1.0).max(0.0);
    let (subset, _) = solver::best_play(&c.game.hand, &c.game.levels, c.game.eval_ctx());
    if subset.iter().any(|s| skip_slots.contains(s)) {
        return None;
    }
    let pv = c.game.preview_play(&subset, PreviewMode::LuckFree);
    if !pv.valid || pv.dollars != 0.0 || pv.tooth_cost != 0.0 || pv.luck_dependent || pv.score < 1.0 {
        return None;
    }
    let before = c.game.dollars;
    let n_jokers = c.game.jokers.len();
    if c.step(&Action::Play(subset)).is_err() || c.game.state != State::RoundEval {
        return None;
    }
    // Round-end random destruction (Gros Michel, Cavendish...) is luck the
    // projection cannot know.
    if c.game.dollars != before + expected_delta || c.game.jokers.len() != n_jokers {
        return None;
    }
    Some(c.game.round_eval_dollars)
}

fn payout_of(e: &EnvCore) -> f64 {
    (2f64.powf(e.obs().g_x[GX_PAYOUT] as f64 * 8.0) - 1.0).round()
}

#[test]
fn projected_payout_matches_engine_in_shop_blindselect_and_with_held_gold() {
    let (mut n_shop, mut n_bs, mut n_gold, mut n_pack) = (0usize, 0usize, 0usize, 0usize);
    for ep in 0..150u64 {
        let mut cfg = cfg_for(ep, 4, &[]);
        cfg.stake = 1 + (ep % 8) as u8;
        walk(cfg, 250_000 + ep, 260, |e, rng| {
            if rng.below(3) != 0 {
                return;
            }
            match e.game.state {
                State::Shop | State::BlindSelect | State::PackOpen => {
                    let projected = payout_of(e);
                    let mut c = e.clone();
                    // Walk to the next live round with money-neutral steps.
                    for _ in 0..3 {
                        let st = c.game.state;
                        let r = match st {
                            State::PackOpen => c.step(&Action::SkipPack),
                            State::Shop => c.step(&Action::EndShop),
                            State::BlindSelect => c.step(&Action::SelectBlind),
                            _ => break,
                        };
                        if r.is_err() {
                            return;
                        }
                        if c.game.state == State::SelectingHand {
                            break;
                        }
                    }
                    if c.game.state != State::SelectingHand {
                        return;
                    }
                    // The projection is about the blind about to be played: a
                    // boss that changes hands/discards on entry is only
                    // visible once the round starts, so compare when the
                    // round's hands/discards are the ones the projection saw.
                    if c.game.hands_left != e.game.hands_left || c.game.discards_left != e.game.discards_left {
                        return;
                    }
                    // Blind-select triggers (Riff-Raff, Marble Joker...) create
                    // random cards the projection cannot know.
                    if c.game.jokers.len() != e.game.jokers.len() || c.game.deck.cards.len() + c.game.hand.len() != e.game.deck.cards.len() + e.game.hand.len() {
                        return;
                    }
                    if c.game.hand.iter().any(|h| h.enhancement == balatro_engine::card::Enhancement::Gold || h.seal.is_some()) {
                        return;
                    }
                    let Some(actual) = clear_and_read_payout(&mut c, &[], 0.0) else { return };
                    assert_eq!(projected, actual.round(), "{:?}: projected {projected} vs engine {actual} (stake {}, jokers {:?}) dollars {} hands {} mph {} deck {} bod {:?} live {:?} states {:?} int {} cap {} noint {} x {}", e.game.state, e.game.stake, e.game.jokers.iter().map(|j| j.kind.key()).collect::<Vec<_>>(), e.game.dollars, e.game.hands_left, e.game.money_per_hand, e.game.deck_id, e.blind_on_deck(), c.game.blind.as_ref().map(|b| (b.kind, b.dollars)), (e.game.blind_states, e.game.jokers.iter().map(|j| (j.rental, j.eternal, j.perishable)).collect::<Vec<_>>(), c.game.jokers.iter().map(|j| (j.rental,j.kind.key())).collect::<Vec<_>>(), c.game.state), e.game.interest_amount, e.game.interest_cap, e.game.no_interest, e.obs().g_x[GX_PAYOUT]);
                    match e.game.state {
                        State::Shop => n_shop += 1,
                        State::BlindSelect => n_bs += 1,
                        _ => n_pack += 1,
                    }
                }
                State::SelectingHand => {
                    // Held Gold (and Red-seal Gold): mark up to two cards that the
                    // clearing play will not use, then compare.
                    let mut c = e.clone();
                    if c.game.hand.iter().any(|h| h.face_down || h.seal.is_some() || h.enhancement == balatro_engine::card::Enhancement::Gold) || c.game.hand.len() < 6 {
                        return;
                    }
                    let (subset, _) = solver::best_play(&c.game.hand, &c.game.levels, c.game.eval_ctx());
                    let held: Vec<usize> = (0..c.game.hand.len()).filter(|s| !subset.contains(s)).collect();
                    if held.len() < 2 {
                        return;
                    }
                    c.game.hand[held[0]].enhancement = balatro_engine::card::Enhancement::Gold;
                    c.game.hand[held[1]].enhancement = balatro_engine::card::Enhancement::Gold;
                    c.game.hand[held[1]].seal = Some(balatro_engine::card::Seal::Red); // Gold $3 + Red-seal Gold $3 x2 = $9
                    c.game.hand[held[0]].debuff = false;
                    c.game.hand[held[1]].debuff = false;
                    // Debuffed-by-boss held Gold pays nothing; the projection
                    // honours the card's own debuff flag, which we just cleared.
                    let projected = payout_of(&c);
                    // Gold $3 + Red-seal Gold $3 x2, each repeated once per active Mime
                    // (state_events.lua:187-205), less the rent the same loop charges.
                    let mimes = c.game.jokers.iter().filter(|j| j.kind.key() == "j_mime" && !j.debuff && !(j.perishable && j.perish_tally <= 1)).count() as f64;
                    let rent = 3.0 * c.game.jokers.iter().filter(|j| j.rental).count() as f64;
                    let gold = 9.0 + 6.0 * mimes;
                    let Some(actual) = clear_and_read_payout(&mut c, &held, gold - rent) else { return };
                    assert_eq!(projected, actual.round(), "held gold: projected {projected} vs engine {actual}");
                    n_gold += 1;
                }
                _ => {}
            }
        });
    }
    eprintln!("payout extended: shop {n_shop}, blind-select {n_bs}, pack {n_pack}, held-gold {n_gold}");
    assert!(n_shop > 40 && n_bs > 40 && n_gold > 40, "too few comparisons: shop {n_shop} bs {n_bs} pack {n_pack} gold {n_gold}");
}

/// Rocket upgrades its payout when a boss falls, BEFORE the round pays (the
/// end-of-round joker pass runs first): the projection must include the $2.
#[test]
fn projected_payout_includes_rocket_upgrade_on_boss() {
    let mut e = find_state(4, |e| e.game.state == State::SelectingHand && e.game.blind.as_ref().is_some_and(|b| b.kind == BlindKind::Boss), &[]);
    e.set_jokers(&["j_rocket".to_string()]).unwrap();
    let boss_proj = payout_of(&e);
    let mut c = e.clone();
    let actual = clear_and_read_payout(&mut c, &[], 0.0).expect("clean clear");
    assert_eq!(boss_proj, actual.round(), "boss: projected {boss_proj} vs engine {actual}");
    let mut without = e.clone();
    without.set_jokers(&[]).unwrap();
    let base = payout_of(&without);
    // Rocket pays $1 base + $2 upgrade at the boss.
    assert_eq!(boss_proj - base, 3.0, "Rocket on a boss pays 1 + 2");
}

/// Mime repeats a held Gold card's end-of-round $3 (state_events.lua:171-230,
/// card.lua:2879), so the payout projection must count one extra pass per Mime
/// (also through a Blueprint copy): joker-branch fidelity sweep.
#[test]
fn projected_payout_counts_mime_on_held_gold() {
    let mut n = 0;
    for ep in 0..40u64 {
        walk(cfg_for(ep, 4, &[]), 440_000 + ep, 200, |e, _| {
            if e.game.state != State::SelectingHand
                || e.game.hand.len() < 6
                || e.game.hand.iter().any(|h| h.face_down || h.seal.is_some() || h.enhancement == balatro_engine::card::Enhancement::Gold)
            {
                return;
            }
            for jokers in [vec!["j_mime"], vec!["j_blueprint", "j_mime"], vec!["j_mime", "j_mime"]] {
                let mut c = e.clone();
                c.set_jokers(&jokers.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
                let (subset, _) = solver::best_play(&c.game.hand, &c.game.levels, c.game.eval_ctx());
                let held: Vec<usize> = (0..c.game.hand.len()).filter(|s| !subset.contains(s)).collect();
                if held.len() < 2 {
                    return;
                }
                c.game.hand[held[0]].enhancement = balatro_engine::card::Enhancement::Gold;
                c.game.hand[held[0]].debuff = false;
                let mimes = if jokers.len() == 2 && jokers[1] == "j_mime" { 2.0 } else { 1.0 };
                let projected = payout_of(&c);
                // one Gold card: $3 per pass, 1 + mimes passes
                let Some(actual) = clear_and_read_payout(&mut c, &held, 3.0 * (1.0 + mimes)) else { continue };
                assert_eq!(projected, actual.round(), "mime {jokers:?}: projected {projected} vs engine {actual}");
                n += 1;
            }
        });
    }
    assert!(n > 20, "too few Mime comparisons: {n}");
}

/// `core::MODELED_SKIP_TAGS` is the engine's own list (all 24 tags of the
/// catalog), so the env's skip mask cannot drift from what the engine applies.
#[test]
fn modeled_skip_tag_list_is_the_engines() {
    let listed: std::collections::BTreeSet<&str> =
        balatro_env::core::MODELED_SKIP_TAGS.iter().copied().collect();
    assert_eq!(listed.len(), 24);
    for k in &listed {
        assert!(skip_tag_modeled(k) && balatro_engine::game::tag_is_modeled(k));
    }
    assert!(!skip_tag_modeled("tag_not_in_the_engine"));
}

/// "ZERO (not stale) when not applicable": the live-round columns of g_pv
/// (hands/discards left, hands played, discards used, remaining, pace) are zero
/// outside SelectingHand and sub_play is zero too.
#[test]
fn live_round_columns_are_zero_outside_selecting_hand() {
    let (mut live, mut other) = (0usize, 0usize);
    for ep in 0..40u64 {
        walk(cfg_for(ep, 4, &[]), 330_000 + ep, 200, |e, _| {
            let o = e.obs();
            let cols = [PV_HANDS_LEFT, PV_DISCARDS_LEFT, PV_HANDS_PLAYED, PV_DISCARDS_USED, PV_L_REMAINING, PV_L_PACE, PV_VALID];
            if e.game.state == State::SelectingHand {
                assert!(o.g_pv[PV_HANDS_LEFT] > 0.0 || e.game.hands_left == 0);
                live += 1;
            } else {
                for c in cols {
                    assert_eq!(o.g_pv[c], 0.0, "g_pv[{c}] stale in {:?}", e.game.state);
                }
                assert!(o.sub_play.iter().all(|&v| v == 0.0));
                other += 1;
            }
        });
    }
    assert!(live > 100 && other > 100);
}

// ---------------------------------------------------------------------------
// auto_order: the engine arranges the jokers (the development log section 6)
// ---------------------------------------------------------------------------

/// With `auto_order` the agent always sees an engine-ordered board:
/// * `move_joker` is never legal unless a Ceremonial Dagger is owned;
/// * right after the joker set changes the board is already in macro order
///   (asking the macro again changes nothing);
/// * on copy-joker boards every hand state is already in per-hand order.
#[test]
fn auto_order_arranges_the_board_and_masks_moves() {
    let (mut seen, mut set_changes, mut copier_hands, mut dagger, mut reordered) = (0, 0, 0, 0, 0);
    let (mut searches, mut steps) = (0u64, 0u64);
    let ids = |e: &EnvCore| {
        let mut v: Vec<u64> = e.game.jokers.iter().map(|j| j.sort_id).collect();
        v.sort_unstable();
        v
    };
    for ep in 0..160u64 {
        let mut cfg = cfg_for(ep, 4, &[]);
        cfg.auto_order = true;
        cfg.unlock_mode = UnlockMode::Full;
        let mut e = EnvCore::new(cfg);
        e.reset(&seed_from_int(81_000 + ep));
        let mut rng = Rng(ep ^ 0x0BAD_C0DE_1234_5678);
        for _ in 0..400 {
            if e.done {
                break;
            }
            let before = ids(&e);
            let order_before: Vec<u64> = e.game.jokers.iter().map(|j| j.sort_id).collect();
            let searches_before = e.order_searches;
            if !step_policy(&mut e, &mut rng) {
                break;
            }
            steps += 1;
            // (the counter resets with the episode; a step that ends it adds 0)
            searches += e.order_searches.saturating_sub(searches_before) as u64;
            let g = &e.game;
            if e.done || g.jokers.len() < 2 {
                continue;
            }
            seen += 1;
            let after = ids(&e);
            let has_dagger = g.jokers.iter().any(|j| j.kind.key() == "j_ceremonial");
            let m = e.masks();
            if has_dagger {
                dagger += 1;
                continue; // the agent's own victim choice may stand
            }
            assert!(!m.action_type[A_MOVE_JOKER], "move_joker legal without a Ceremonial Dagger");
            assert!(m.joker_move.iter().all(|&b| !b));
            let order_after: Vec<u64> = g.jokers.iter().map(|j| j.sort_id).collect();
            if before == after && order_before != order_after {
                reordered += 1; // same set, engine changed the order (per-hand or blind select)
            }
            if g.state == State::SelectingHand && g.joker_order_hand_dependent() {
                copier_hands += 1;
                if let Some(c) = g.best_joker_order_for_hand_with(120) {
                    assert!(!c.changed, "copy-joker hand state not in per-hand order (ep {ep})");
                }
            } else if before != after && !g.joker_order_hand_dependent() {
                set_changes += 1;
                if let Some(c) = g.best_joker_order_macro_with(120) {
                    assert!(!c.changed, "board not in macro order right after a joker-set change (ep {ep})");
                }
            }
        }
    }
    eprintln!(
        "auto_order: {seen} states with >=2 jokers, {set_changes} set changes checked, \
         {copier_hands} copy-joker hand states checked, {dagger} Dagger states, {reordered} same-set reorders, \
         {searches} macro searches over {steps} steps"
    );
    assert!(seen > 3000 && set_changes > 150, "coverage too thin: {seen} / {set_changes}");
    // The macro search runs on joker-set changes, engine shuffles and once per
    // ante — never per step or per blind selection (that cost 4x the env time).
    assert!((searches as f64) < 0.10 * steps as f64, "macro search too frequent: {searches} / {steps}");
}
