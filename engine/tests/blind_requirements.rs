//! `Game::blind_requirements` equals the chips `select_blind` actually sets,
//! observed from every state (BlindSelect, SelectingHand, RoundEval, Shop,
//! PackOpen), for every stake / deck (Plasma included) and ante (into the
//! endless range) — and it never reveals the next ante's boss early.

use balatro_engine::content;
use balatro_engine::game::{BlindKind, Game, State};
use std::collections::{HashMap, HashSet};

fn all_unlocked() -> HashSet<String> {
    let mut s = HashSet::new();
    for t in [content::JOKERS, content::TAROTS, content::PLANETS, content::VOUCHERS] {
        for c in t {
            s.insert(c.key.to_string());
        }
    }
    s
}

#[derive(Default)]
struct Cover {
    runs: u64,
    snapshots: u64,
    by_state: HashMap<&'static str, u64>,
    unknown_boss_snapshots: u64,
    known_boss_snapshots_checked: u64,
    max_ante: i32,
    plasma_runs: u64,
    stakes: [u64; 9],
    selects: u64,
    skips: u64,
}

fn state_name(s: State) -> &'static str {
    match s {
        State::BlindSelect => "BlindSelect",
        State::SelectingHand => "SelectingHand",
        State::RoundEval => "RoundEval",
        State::Shop => "Shop",
        State::PackOpen => "PackOpen",
        State::GameOver => "GameOver",
    }
}

fn run(i: u64, cov: &mut Cover) {
    let deck = (i % 15) as u8;
    let stake = 1 + ((i / 15) % 8) as u8;
    let mut g = Game::new_run_deck_staked(&format!("BLR{i:04}"), None, all_unlocked(), stake, deck);
    cov.runs += 1;
    cov.stakes[stake as usize] += 1;
    if deck == 13 {
        cov.plasma_runs += 1;
    }
    // (ante, blind index) -> chips select_blind really set.
    let mut real: HashMap<(i32, usize), f64> = HashMap::new();
    // Snapshots from every state: (ante, predicted chips[3], boss_known).
    let mut snaps: Vec<(i32, [f64; 3], bool, &'static str)> = Vec::new();
    let mut steps = 0;
    while steps < 600 && g.ante <= 11 && g.state != State::GameOver {
        steps += 1;
        let req = g.blind_requirements();
        cov.snapshots += 1;
        *cov.by_state.entry(state_name(g.state)).or_insert(0) += 1;
        cov.max_ante = cov.max_ante.max(g.ante);
        snaps.push((g.ante, req.chips, req.boss_known, state_name(g.state)));

        // No-leak: while the boss is unknown, the answer must not depend on
        // which boss the engine already drew for the next ante.
        if !req.boss_known {
            cov.unknown_boss_snapshots += 1;
            for other in ["bl_wall", "bl_needle", "bl_final_vessel", "bl_hook"] {
                let mut c = g.clone();
                c.boss = other.to_string();
                assert_eq!(
                    c.blind_requirements(),
                    req,
                    "boss identity leaked in {} (ante {}, boss swapped to {other})",
                    state_name(g.state),
                    g.ante
                );
            }
            // Base x2.
            let base = balatro_engine::game::get_blind_amount(g.ante, g.scaling);
            assert_eq!(req.chips[2], base * 2.0 * g.ante_scaling as f64);
        }
        if g.state == State::BlindSelect {
            assert!(req.boss_known, "boss must be known on the blind-select screen");
        }

        match g.state {
            State::BlindSelect => {
                let kind = g.blind_on_deck;
                // Sometimes skip Small / Big (tags) instead of playing them.
                if kind != BlindKind::Boss && (i + steps as u64) % 5 == 0 {
                    let boss_before = g.boss.clone();
                    g.skip_blind();
                    cov.skips += 1;
                    if g.boss != boss_before {
                        // A Boss Tag (tag.lua) legitimately redraws the ante's
                        // boss: earlier snapshots of this ante no longer
                        // describe the boss that will be played.
                        for s in snaps.iter_mut().filter(|s| s.0 == g.ante) {
                            s.2 = false;
                        }
                    }
                    continue;
                }
                let idx = kind as usize;
                let predicted = req.chips[idx];
                g.select_blind();
                cov.selects += 1;
                let actual = g.blind.as_ref().unwrap().chips;
                assert_eq!(
                    predicted.to_bits(),
                    actual.to_bits(),
                    "select_blind chips differ from the accessor (ante {}, {:?}, stake {stake}, deck {deck})",
                    g.ante,
                    kind
                );
                real.insert((g.ante, idx), actual);
                // Win the round instantly so the run walks through antes.
                g.blind.as_mut().unwrap().chips = 1.0;
            }
            State::SelectingHand => {
                let n = g.hand.len().min(5);
                g.play((0..n).collect());
            }
            State::RoundEval => g.cash_out(),
            State::Shop => {
                if steps % 3 == 0 {
                    // Open the shop's first pack sometimes to cover PackOpen.
                    let _ = g.buy_pack(0);
                }
                if g.state == State::Shop {
                    g.end_shop();
                }
            }
            State::PackOpen => g.pack_skip(),
            State::GameOver => break,
        }
    }
    // Compare every snapshot against what the engine later set.
    for (ante, chips, boss_known, st) in snaps {
        for idx in 0..3 {
            if idx == 2 && !boss_known {
                continue; // generic x2 placeholder, checked for no-leak above
            }
            if let Some(&r) = real.get(&(ante, idx)) {
                assert_eq!(
                    chips[idx].to_bits(),
                    r.to_bits(),
                    "snapshot in {st} (ante {ante}) blind {idx}: predicted {} but select_blind set {r}",
                    chips[idx]
                );
                if idx == 2 {
                    cov.known_boss_snapshots_checked += 1;
                }
            }
        }
    }
}

#[test]
fn blind_requirements_match_select_blind() {
    let mut cov = Cover::default();
    for i in 0..240 {
        run(i, &mut cov);
    }
    eprintln!(
        "blind_requirements: {} runs, {} snapshots {:?}, {} unknown-boss snapshots (no-leak swapped x4 each), \
         {} known-boss snapshots verified vs select_blind, {} selects, {} skips, max ante {}, plasma runs {}, per-stake runs {:?}",
        cov.runs,
        cov.snapshots,
        cov.by_state,
        cov.unknown_boss_snapshots,
        cov.known_boss_snapshots_checked,
        cov.selects,
        cov.skips,
        cov.max_ante,
        cov.plasma_runs,
        &cov.stakes[1..]
    );
    assert!(cov.max_ante >= 10, "endless-range antes not reached: {}", cov.max_ante);
    assert!(cov.unknown_boss_snapshots >= 200);
    assert!(cov.known_boss_snapshots_checked >= 200);
    for st in ["BlindSelect", "SelectingHand", "RoundEval", "Shop"] {
        assert!(cov.by_state.get(st).copied().unwrap_or(0) > 100, "state {st}");
    }
}
