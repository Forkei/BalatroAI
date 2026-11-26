//! The two card-order config keys of the env: `auto_card_order` and `ordered_targets`.
//!
//! * Both default to off (the env is then bit-identical to before: the committed golden
//!   digests in `golden_digest.rs` prove it for v3 / v4).
//! * `auto_card_order`: (a) the `sub_play` rows equal an independent recomputation from
//!   `Game::preview_subsets_best_order_into`; (b) the score of every play the env makes
//!   equals the best-order preview taken just before it (no luck, no Hook) and is never
//!   below the unarranged preview; (c) with the key off a play scores its UNARRANGED
//!   preview, so the key really changes plays.
//! * `ordered_targets`: with two targets, the LAST one is copied onto the first by The
//!   Death, whatever their hand slots; with the key off the higher slot is the source.

use balatro_engine::card::{Card, Enhancement, Seal, Suit};
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::State;
use balatro_engine::preview::{PlayPreview, PreviewMode, SUBSETS};
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, LastPlay, UnlockMode};
use balatro_env::spec::*;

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

const RICH: &[&str] = &[
    "j_hanging_chad", "j_photograph", "j_raised_fist", "j_baron", "j_shoot_the_moon", "j_mime",
    "j_triboulet", "j_smiley", "j_scholar", "j_fibonacci", "j_even_steven", "j_odd_todd",
    "j_greedy_joker", "j_bloodstone", "j_ancient", "j_walkie_talkie", "j_onyx_agate", "j_hack",
    "j_sock_and_buskin", "j_pareidolia", "j_splash",
];

struct Probe {
    best: PlayPreview,
    base: PlayPreview,
}

fn cfg(auto: bool, ep: u64) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Full;
    c.deck = (ep % 15) as u8;
    c.max_steps = 500;
    c.auto_card_order = auto;
    c
}

fn expect_row(p: &PlayPreview, n_played: usize) -> [f32; F_SUB_PLAY] {
    let mut r = [0f32; F_SUB_PLAY];
    if !p.valid || p.played_face_down || p.held_hidden_matters {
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

/// One episode with rich jokers injected at the start and random legal plays; the other
/// states take a harmless action. `before` sees every state in which a play is about to
/// be made (with the subset) and returns what `after` needs together with the step's
/// `LastPlay`.
fn drive<C>(
    auto: bool,
    ep: u64,
    steps: usize,
    mut before: impl FnMut(&mut EnvCore, &[usize]) -> C,
    mut after: impl FnMut(C, &LastPlay),
) {
    let mut e = EnvCore::new(cfg(auto, ep));
    e.reset(&seed_from_int(9000 + ep));
    let mut rng = Rng(ep * 7919 + 13);
    for _ in 0..3 {
        let k = RICH[rng.below(RICH.len())];
        e.game.debug_add_joker(k, None);
    }
    for _ in 0..steps {
        if e.done {
            break;
        }
        let legal = e.legal_actions();
        if legal.is_empty() {
            break;
        }
        let mut ctx = None;
        let a = match e.game.state {
            State::SelectingHand => {
                // lower the blind now and then so that rounds end and the antes advance
                if let Some(b) = e.game.blind.as_ref() {
                    if rng.below(10) < 3 {
                        e.game.chips = (b.chips - 1.0).max(0.0);
                    }
                }
                let legal = e.legal_actions();
                let plays: Vec<&Action> = legal.iter().filter(|a| matches!(a, Action::Play(_))).collect();
                if plays.is_empty() {
                    legal[rng.below(legal.len())].clone()
                } else {
                    let a = plays[rng.below(plays.len())].clone();
                    if let Action::Play(p) = &a {
                        ctx = Some(before(&mut e, p));
                    }
                    a
                }
            }
            State::BlindSelect => Action::SelectBlind,
            State::RoundEval => Action::CashOut,
            _ => {
                let calm: Vec<&Action> = legal
                    .iter()
                    .filter(|a| matches!(a, Action::EndShop | Action::SkipPack | Action::CashOut))
                    .collect();
                if calm.is_empty() {
                    legal[rng.below(legal.len())].clone()
                } else {
                    calm[rng.below(calm.len())].clone()
                }
            }
        };
        let out = e.step(&a).expect("legal action rejected");
        if let (Some(c), Some(lp)) = (ctx, out.last_play) {
            after(c, &lp);
        }
    }
}

#[test]
fn defaults_are_off() {
    let c = EnvConfig::default();
    assert!(!c.auto_card_order && !c.ordered_targets);
    let c4 = EnvConfig::default().with_obs_version(4);
    assert!(!c4.auto_card_order && !c4.ordered_targets);
}

#[test]
fn auto_card_order_shows_what_happens() {
    let (mut rows_checked, mut checked, mut gained) = (0usize, 0usize, 0usize);
    for ep in 0..200u64 {
        drive(
            true,
            ep,
            400,
            |e, p| {
                // (a) the observation rows are the best-order previews
                let o = e.obs();
                let mut buf = Vec::new();
                e.game.preview_subsets_best_order_into(&mut buf);
                for (k, pv) in buf.iter().enumerate() {
                    if !pv.valid {
                        continue;
                    }
                    let want = expect_row(pv, SUBSETS[k].len as usize);
                    let got = &o.sub_play[k * F_SUB_PLAY..(k + 1) * F_SUB_PLAY];
                    for c in 0..F_SUB_PLAY {
                        assert_eq!(got[c].to_bits(), want[c].to_bits(), "ep {ep} row {k} col {c}");
                    }
                    rows_checked += 1;
                }
                // (b) what will happen
                let best = e.game.best_card_order(p).expect("playable");
                let base = e.game.preview_play(p, PreviewMode::LuckFree);
                Probe { best: best.preview, base }
            },
            |probe, lp| {
                let (best, base) = (probe.best, probe.base);
                if best.luck_dependent || best.pre_scoring_random || best.debuffed_hand {
                    return;
                }
                assert!(best.score >= base.score, "ep {ep}: best {} < unarranged {}", best.score, base.score);
                assert_eq!(lp.score, best.score, "ep {ep}: the play scored {} but the best-order preview said {}", lp.score, best.score);
                checked += 1;
                gained += (best.score > base.score) as usize;
            },
        );
    }
    eprintln!("auto_card_order env: {checked} scores equal the best-order preview, {gained} beat the unarranged order, {rows_checked} sub_play rows checked");
    assert!(checked >= 1500, "{checked}");
    assert!(gained >= 20, "only {gained} plays gained from the arrangement: no teeth");
}

#[test]
fn off_plays_the_unarranged_order() {
    let (mut checked, mut would_gain) = (0usize, 0usize);
    for ep in 0..200u64 {
        drive(
            false,
            ep,
            300,
            |e, p| {
                let best = e.game.best_card_order(p).expect("playable");
                let base = e.game.preview_play(p, PreviewMode::LuckFree);
                Probe { best: best.preview, base }
            },
            |probe, lp| {
                let (best, base) = (probe.best, probe.base);
                if best.luck_dependent || best.pre_scoring_random || best.debuffed_hand {
                    return;
                }
                assert_eq!(lp.score, base.score);
                checked += 1;
                would_gain += (best.score > base.score) as usize;
            },
        );
    }
    eprintln!("key off: {checked} plays equal the unarranged preview, {would_gain} of them would gain from an arrangement");
    assert!(checked >= 1500);
    assert!(would_gain >= 20);
}

fn card(rank: char, suit: char, enh: Enhancement, seal: Option<Seal>, i: usize) -> Card {
    let mut c = Card::new(rank_from_letter(rank), suit_from_letter(suit));
    c.enhancement = enh;
    c.seal = seal;
    c.unique_val = 1.0 - (i as f64 + 1.0) / 1603301.0;
    c.sort_id = 6000 + i as u64;
    c
}

/// Hand `[A steel, K, 5 glass red-seal, 3]` and a Death in the consumable row.
fn death_env(ordered: bool) -> EnvCore {
    let mut c = EnvConfig::default().with_obs_version(4);
    c.unlock_mode = UnlockMode::Full;
    c.ordered_targets = ordered;
    let mut e = EnvCore::new(c);
    e.reset(&seed_from_int(31337));
    e.step(&Action::SelectBlind).unwrap();
    assert_eq!(e.game.state, State::SelectingHand);
    e.game.hand = vec![
        card('A', 'S', Enhancement::Steel, None, 0),
        card('K', 'H', Enhancement::None, None, 1),
        card('5', 'D', Enhancement::Glass, Some(Seal::Red), 2),
        card('3', 'C', Enhancement::None, None, 3),
    ];
    e.game.debug_add_consumable("c_death");
    e
}

#[test]
fn ordered_targets_copy_the_last_target() {
    for ordered in [true, false] {
        for targets in [vec![0usize, 2], vec![2, 0], vec![1, 3], vec![3, 1], vec![0, 1], vec![1, 0]] {
            let mut e = death_env(ordered);
            let before: Vec<i32> = e.game.hand.iter().map(|c| c.id).collect();
            assert_eq!(before, vec![14, 13, 5, 3]);
            let a = Action::UseConsumable(0, targets.clone());
            assert!(e.validate(&a).is_ok(), "{targets:?}");
            e.step(&a).unwrap();
            let after: Vec<i32> = e.game.hand.iter().map(|c| c.id).collect();
            let (lo, hi) = (targets[0].min(targets[1]), targets[0].max(targets[1]));
            // key on: the card clicked LAST is copied; key off: the card at the higher slot
            let src_rank = if ordered { before[targets[1]] } else { before[hi] };
            assert_eq!(after[lo], src_rank, "ordered={ordered} targets={targets:?} hand {after:?}");
            assert_eq!(after[hi], src_rank, "ordered={ordered} targets={targets:?} hand {after:?}");
            // the two cards that were not targeted did not move
            for k in 0..4 {
                if k != lo && k != hi {
                    assert_eq!(after[k], before[k]);
                }
            }
        }
    }
    // the enhancement travels with the copied Ace, and with the key off the Ace is overwritten instead
    let mut e = death_env(true);
    e.step(&Action::UseConsumable(0, vec![2, 0])).unwrap();
    let steel_spades = e.game.hand.iter().filter(|c| c.enhancement == Enhancement::Steel && c.suit == Suit::Spades).count();
    assert_eq!(steel_spades, 2);
    let mut e = death_env(false);
    e.step(&Action::UseConsumable(0, vec![2, 0])).unwrap();
    let steel_spades = e.game.hand.iter().filter(|c| c.enhancement == Enhancement::Steel && c.suit == Suit::Spades).count();
    assert_eq!(steel_spades, 0, "the old rule overwrites the Ace: it can only copy a lower card upward");
}
