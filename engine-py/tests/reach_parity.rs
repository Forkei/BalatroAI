//! Env revision 5 reach, against the real game (the development log section 22).
//!
//! The Lua oracle (`tools/reach_parity/gen_vectors.lua`, fixture `reach_vectors.tsv`, 780 rows)
//! runs the real game with a long hand (11 to 32 cards) and, like a human, plays, discards and aims
//! consumables at cards anywhere in the hand, including positions past the 10-slot window and past
//! 16 tokens. This test drives the same actions through `EnvCore` at obs_version 5 the way a
//! policy must: the `Reach` action brings the named cards into the window, then the window-slot
//! action is translated by the env. After every action the whole state (round chips, hands and
//! discards left, dollars, hand size, the hand in order, deck and discard sizes, consumables) must
//! equal the real game's.
//!
//! Teeth: without the reach swaps the same window actions play other cards and the replay fails;
//! a revision-4 env cannot express most of the rows at all.

use balatro_engine::card::{Card, Edition, Enhancement, Seal, Suit};
use balatro_engine::game::{Game, State};
use balatro_env::core::{Action, EnvConfig, EnvCore};
use balatro_env::spec::*;

const FIXTURE: &str = include_str!("../../engine/tests/fixtures/reach_vectors.tsv");

fn state_name(g: &Game) -> &'static str {
    match g.state {
        State::BlindSelect => "BLIND_SELECT",
        State::SelectingHand => "SELECTING_HAND",
        State::RoundEval => "ROUND_EVAL",
        State::Shop => "SHOP",
        State::GameOver => "GAME_OVER",
        State::PackOpen => "PACK",
    }
}

fn fmt_g(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn col_matches(got: &str, want: &str) -> bool {
    got == want || matches!((got.parse::<f64>(), want.parse::<f64>()), (Ok(a), Ok(b)) if a == b)
}

fn card_cell(c: &Card) -> String {
    let s = match c.suit {
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
        Suit::Clubs => 'C',
        Suit::Diamonds => 'D',
    };
    let r = match c.id {
        2..=9 => char::from(b'0' + c.id as u8),
        10 => 'T',
        11 => 'J',
        12 => 'Q',
        13 => 'K',
        _ => 'A',
    };
    let enh = match c.enhancement {
        Enhancement::None => "-",
        Enhancement::Bonus => "m_bonus",
        Enhancement::Mult => "m_mult",
        Enhancement::Wild => "m_wild",
        Enhancement::Glass => "m_glass",
        Enhancement::Steel => "m_steel",
        Enhancement::Stone => "m_stone",
        Enhancement::Gold => "m_gold",
        Enhancement::Lucky => "m_lucky",
    };
    let ed = match c.edition {
        None => "-",
        Some(Edition::Foil) => "foil",
        Some(Edition::Holo) => "holo",
        Some(Edition::Polychrome) => "polychrome",
        Some(Edition::Negative) => "negative",
    };
    let seal = match c.seal {
        None => "-",
        Some(Seal::Gold) => "Gold",
        Some(Seal::Red) => "Red",
        Some(Seal::Blue) => "Blue",
        Some(Seal::Purple) => "Purple",
    };
    format!("{s}_{r}:{enh}:{ed}:{seal}")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// Reach, then the window action (the behaviour under test).
    Reach,
    /// The window action without the reach swaps (a policy that could not reach).
    NoSwap,
}

struct Report {
    rows: usize,
    failures: Vec<String>,
    /// plays / discards / targets that name a card outside the 10-slot window
    far_actions: usize,
    /// ... and past the 16 hand tokens of revisions 3 and 4
    past_16: usize,
    reaches: usize,
    inexpressible: usize,
}

fn replay(version: u8, mode: Mode) -> Report {
    let mut rep = Report { rows: 0, failures: Vec::new(), far_actions: 0, past_16: 0, reaches: 0, inexpressible: 0 };
    let mut env: Option<EnvCore> = None;
    for line in FIXTURE.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 14, "bad column count ({}): {line}", f.len());
        assert_eq!(f[0], "RCH");
        let (scen, seed, action) = (f[1], f[2], f[3]);
        let ctx = format!("{scen} {seed} #{} {action}", rep.rows);
        let mut parts = action.split(':');
        let verb = parts.next().unwrap();
        let args: Vec<&str> = parts.collect();
        let mut err: Option<String> = None;
        let pos = |a: &str| -> Vec<usize> { a.split('.').map(|p| p.parse::<usize>().unwrap() - 1).collect() };
        if verb == "start" {
            let n: i64 = args[1].parse().unwrap();
            let mut cfg = EnvConfig::default().with_obs_version(version);
            cfg.max_steps = 100_000;
            let mut e = EnvCore::new(cfg);
            e.reset(args[0]);
            e.game.hand_size = n; // the oracle changed the hand size before the blind was picked
            env = Some(e);
        } else {
            let e = env.as_mut().expect("action before start");
            match verb {
                "select_blind" => {
                    if let Err(m) = e.step(&Action::SelectBlind) {
                        err = Some(m);
                    }
                }
                "play_live" | "discard" => {
                    let t = pos(args[0]);
                    if verb == "play_live" {
                        e.game.blind.as_mut().unwrap().chips = 1e300;
                    }
                    if t.iter().any(|&r| r >= HAND_WINDOW) {
                        rep.far_actions += 1;
                    }
                    if t.iter().any(|&r| r >= MAX_HAND) {
                        rep.past_16 += 1;
                    }
                    // bring the named cards into the window: swap each outside card with a free window slot
                    let mut stuck = false;
                    if mode == Mode::Reach {
                        loop {
                            let perm = e.hand_perm();
                            let slots: Vec<usize> = t.iter().map(|&r| perm.unmap(r)).collect();
                            let Some(&p) = slots.iter().find(|&&s| s >= HAND_WINDOW) else { break };
                            let m = e.masks();
                            let free = (0..HAND_WINDOW.min(e.game.hand.len()))
                                .find(|s| !slots.contains(s) && !m.card_forced_at(perm.map(*s)));
                            let Some(s) = free else { stuck = true; break };
                            if let Err(m) = e.step(&Action::Reach(p, s)) {
                                err = Some(format!("reach refused: {m}"));
                                stuck = true;
                                break;
                            }
                            rep.reaches += 1;
                        }
                    }
                    if !stuck {
                        let perm = e.hand_perm();
                        let win = perm.window_sorted(&t);
                        if win.iter().any(|&s| s >= HAND_WINDOW) || win.iter().any(|&s| s >= e.hand_cap()) {
                            rep.inexpressible += 1;
                            if mode == Mode::Reach {
                                err = Some(format!("cards {t:?} are not in the window {win:?}"));
                            }
                        } else {
                            let win_action =
                                if verb == "play_live" { Action::Play(win.clone()) } else { Action::Discard(win.clone()) };
                            let real = e.action_from_window(win_action);
                            if mode == Mode::Reach {
                                let want = if verb == "play_live" { Action::Play(t.clone()) } else { Action::Discard(t.clone()) };
                                if real != want {
                                    err = Some(format!("window action maps to {real:?}, wanted {want:?}"));
                                }
                            }
                            if let Err(m) = e.step(&real) {
                                err = Some(format!("env refused {real:?}: {m}"));
                            }
                        }
                    }
                }
                "craft_consumable" => e.game.debug_add_consumable(args[0]),
                "use" => {
                    let slot: usize = args[0].parse().unwrap();
                    let t = pos(args[1]);
                    let usable = args[2] == "1";
                    if t.iter().any(|&r| r >= HAND_WINDOW) {
                        rep.far_actions += 1;
                    }
                    if t.iter().any(|&r| r >= MAX_HAND) {
                        rep.past_16 += 1;
                    }
                    let a = Action::UseConsumable(slot - 1, t.clone());
                    if t.iter().any(|&r| r >= e.hand_cap()) {
                        rep.inexpressible += 1; // a target past the hand tokens of the revision
                    } else {
                        let before = e.game.consumables.len();
                        match e.step(&a) {
                            Ok(_) => {
                                if usable != (e.game.consumables.len() < before) {
                                    err = Some(format!("usable: oracle={usable} env used={}", e.game.consumables.len() < before));
                                }
                            }
                            Err(m) => err = Some(format!("env refused {a:?}: {m}")),
                        }
                    }
                }
                v => panic!("unknown action {v}"),
            }
        }
        if let Some(m) = err {
            rep.failures.push(format!("[{ctx}] {m}"));
        }
        let g = &env.as_ref().unwrap().game;
        let hand = if g.hand.is_empty() { "-".to_string() } else { g.hand.iter().map(card_cell).collect::<Vec<_>>().join(",") };
        let cons = if g.consumables.is_empty() {
            "-".to_string()
        } else {
            g.consumables.iter().map(|c| c.key.as_str()).collect::<Vec<_>>().join(",")
        };
        let got: [(&str, String); 9] = [
            ("state", state_name(g).to_string()),
            ("chips", fmt_g(g.chips)),
            ("hands_left", g.hands_left.to_string()),
            ("discards_left", g.discards_left.to_string()),
            ("dollars", fmt_g(g.dollars)),
            ("hand", hand),
            ("deck_n", g.deck.cards.len().to_string()),
            ("discard_n", g.discard_pile.len().to_string()),
            ("consumables", cons),
        ];
        // columns: state chips hands_left discards_left dollars hand_size hand deck_n discard_n consumables
        let want_cols = [f[4], f[5], f[6], f[7], f[8], f[10], f[11], f[12], f[13]];
        for ((name, gc), wc) in got.iter().zip(want_cols) {
            if !col_matches(gc, wc) {
                rep.failures.push(format!("[{ctx}] {name}: oracle={wc} env={gc}"));
            }
        }
        if !col_matches(&g.hand_size.to_string(), f[9]) {
            rep.failures.push(format!("[{ctx}] hand_size: oracle={} env={}", f[9], g.hand_size));
        }
        rep.rows += 1;
        if rep.failures.len() > 40 {
            break;
        }
    }
    rep
}

#[test]
fn long_hands_play_discard_and_target_like_the_real_game_through_the_reach_action() {
    let rep = replay(5, Mode::Reach);
    eprintln!(
        "reach parity: {} rows, {} actions on cards outside the window ({} past the 16 old tokens), {} reach actions",
        rep.rows, rep.far_actions, rep.past_16, rep.reaches
    );
    assert!(rep.failures.is_empty(), "{} failures:\n{}", rep.failures.len(), rep.failures.join("\n"));
    assert!(rep.rows >= 700, "{}", rep.rows);
    assert!(rep.far_actions >= 250, "{}", rep.far_actions);
    assert!(rep.past_16 >= 100, "{}", rep.past_16);
    assert!(rep.reaches >= 250, "{}", rep.reaches);
    assert_eq!(rep.inexpressible, 0);
}

/// Teeth: the same window actions without the reach swaps play other cards, and a revision-4 env
/// (16 tokens, no reach) cannot even express the actions on cards past slot 16.
#[test]
fn the_reach_fixture_has_teeth() {
    let no_swap = replay(5, Mode::NoSwap);
    assert!(
        no_swap.failures.len() > 20 || no_swap.rows < 700,
        "skipping the reach swaps still reproduced the real game ({} failures)",
        no_swap.failures.len()
    );
    let r4 = replay(4, Mode::Reach);
    assert!(r4.inexpressible > 0 || !r4.failures.is_empty(), "revision 4 reproduced the long-hand rows");
}
