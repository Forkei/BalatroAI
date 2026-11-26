//! Deep-ante blind requirements, bit for bit (endless mode, antes 1..45 and the
//! overflow edge at ante 39). Fixture: tests/fixtures/deep_blind_vectors.tsv,
//! generated from the REAL game by tools/deep_parity/gen_blind.lua (run from
//! tools/headless_oracle; see the header there). Rows:
//!   BA scaling ante bits          get_blind_amount (misc_functions.lua:919)
//!   BB stake deck ante blind bits chips after the real Blind:set_blind (blind.lua:107)
//!   BW stake deck ante blind bits chips after Blind:disable (The Wall /2, Violet Vessel /3)
//!   BC chips blind cmp mrbones    the round-end test `chips - blind >= 0` and Mr. Bones'
//!                                 `chips / blind >= 0.25` on finite / inf / nan pairs
//!   MOD ...                       Lua's `%`, 10^floor(log10(x)-1) on doubles
//! Comparison is on f64 bits; two NaNs match whatever their sign (a NaN's sign
//! is unobservable in the game: every use is a comparison or arithmetic).

use balatro_engine::game::{get_blind_amount, BlindKind, BlindState, Game, State};
use std::collections::HashSet;

const FIXTURE: &str = include_str!("fixtures/deep_blind_vectors.tsv");

fn parse_bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn deck_idx(key: &str) -> u8 {
    match key {
        "b_red" => 0,
        "b_plasma" => 13,
        _ => panic!("deck {key}"),
    }
}

fn blind_key_state(key: &str) -> [BlindState; 3] {
    match key {
        "bl_small" => [BlindState::Select, BlindState::Upcoming, BlindState::Upcoming],
        "bl_big" => [BlindState::Defeated, BlindState::Select, BlindState::Upcoming],
        _ => [BlindState::Defeated, BlindState::Defeated, BlindState::Select],
    }
}

#[test]
fn deep_blind_requirements_bit_exact() {
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    let mut max_ante = 0;
    let mut nan_rows = 0usize;
    let mut bad: Vec<String> = Vec::new();
    // One game per (stake, deck); each BB row clones it.
    let mut bases: std::collections::HashMap<(u8, String), Game> = Default::default();
    for line in FIXTURE.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "BA" => {
                let scaling: u8 = f[1].parse().unwrap();
                let ante: i32 = f[2].parse().unwrap();
                let want = parse_bits(f[3]);
                let got = get_blind_amount(ante, scaling);
                if !same(got, want) {
                    bad.push(format!("BA scaling {scaling} ante {ante}: want {:016x} got {:016x}", want.to_bits(), got.to_bits()));
                }
                if want.is_nan() {
                    nan_rows += 1;
                }
                *counts.entry("BA").or_default() += 1;
                max_ante = max_ante.max(ante);
            }
            "PRE" => {
                // pow ulp diagnostic: the formula's intermediates before truncation.
                let scaling: usize = f[1].parse().unwrap();
                let ante: i32 = f[2].parse().unwrap();
                let top = [50000.0, 100000.0, 200000.0][scaling - 1];
                let (k, b, c) = (0.75_f64, 1.6_f64, (ante - 8) as f64);
                let d = 1.0 + 0.2 * c;
                let t1 = balatro_engine::game::lua_pow(k * c, d);
                let t2 = balatro_engine::game::lua_pow(b + t1, c);
                let amount = (top * t2).floor();
                for (name, got, want) in [
                    ("t1", t1, parse_bits(f[3])),
                    ("t2", t2, parse_bits(f[4])),
                    ("amount", amount, parse_bits(f[5])),
                ] {
                    if got.to_bits() != want.to_bits() {
                        *counts.entry("PRE_ulp_diff").or_default() += 1;
                        if ante < 14 || ante % 8 == 0 { eprintln!("PRE s{scaling} a{ante} {name} want {:016x} got {:016x}", want.to_bits(), got.to_bits()); }
                    }
                }
                *counts.entry("PRE").or_default() += 1;
            }
            "BB" | "BW" => {
                let stake: u8 = f[1].parse().unwrap();
                let deck = f[2].to_string();
                let ante: i32 = f[3].parse().unwrap();
                let key = f[4];
                let want = parse_bits(f[5]);
                let base = bases.entry((stake, deck.clone())).or_insert_with(|| {
                    Game::new_run_deck_staked(
                        "DEEPBLND",
                        None,
                        HashSet::new(),
                        stake,
                        deck_idx(&deck),
                    )
                });
                let mut g = base.clone();
                g.state = State::BlindSelect;
                g.ante = ante;
                g.item_ctx.ante = ante as i64;
                g.boss = key.to_string();
                g.blind_states = blind_key_state(key);
                g.select_blind();
                if f[0] == "BW" {
                    g.disable_boss();
                }
                let got = g.blind.as_ref().unwrap().chips;
                if !same(got, want) {
                    bad.push(format!("{} stake {stake} {deck} ante {ante} {key}: want {:016x} got {:016x}", f[0], want.to_bits(), got.to_bits()));
                }
                if want.is_nan() {
                    nan_rows += 1;
                }
                if f[0] == "BB" {
                    let kind = g.blind.as_ref().unwrap().kind;
                    assert_eq!(kind == BlindKind::Boss, key != "bl_small" && key != "bl_big");
                }
                *counts.entry(if f[0] == "BB" { "BB" } else { "BW" }).or_default() += 1;
                max_ante = max_ante.max(ante);
            }
            "BC" => {
                let p = |s: &str| -> f64 {
                    match s {
                        "inf" => f64::INFINITY,
                        "-inf" => f64::NEG_INFINITY,
                        "nan" => f64::NAN,
                        "9e15" => 9007199254740993.0,
                        _ => s.parse().unwrap(),
                    }
                };
                let (c, b) = (p(f[1]), p(f[2]));
                let want_clear = f[3] == "1";
                let want_bones = f[4] == "1";
                if balatro_engine::game::round_cleared(c, b) != want_clear {
                    bad.push(format!("BC clear chips {} blind {}: want {want_clear}", f[1], f[2]));
                }
                if balatro_engine::jokers_wave5::mr_bones_saves(c, b) != want_bones {
                    bad.push(format!("BC bones chips {} blind {}: want {want_bones}", f[1], f[2]));
                }
                *counts.entry("BC").or_default() += 1;
            }
            "MOD" => {
                // The `%` rows describe Lua's operator; the engine's helper must match.
                if f[1] == "%" {
                    let (a, b, want) = (parse_bits(f[2]), parse_bits(f[3]), parse_bits(f[4]));
                    let got = balatro_engine::game::lua_mod(a, b);
                    // Diagnostic: how often plain Rust `%` (fmod) would have been wrong.
                    if !same(a % b, want) {
                        *counts.entry("MOD_rust_fmod_differs").or_default() += 1;
                    }
                    if !same(got, want) {
                        bad.push(format!("MOD % {:016x} {:016x}: want {:016x} got {:016x}", a.to_bits(), b.to_bits(), want.to_bits(), got.to_bits()));
                    }
                } else if f[1] == "p10" {
                    let (x, fl, want) = (parse_bits(f[2]), parse_bits(f[3]), parse_bits(f[4]));
                    let got_fl = balatro_engine::game::lua_floor_log10_minus1(x);
                    let got = balatro_engine::game::lua_pow10(got_fl);
                    // Diagnostic: libm pow(10, e) is NOT what LuaJIT computes for e >= 23
                    // (binary exponentiation); using it moved every requirement from ante 21.
                    if 10f64.powf(fl).to_bits() != want.to_bits() {
                        *counts.entry("MOD_libm_pow10_differs").or_default() += 1;
                    }
                    if !same(got_fl, fl) || !same(got, want) {
                        bad.push(format!("MOD p10 {:016x}: floor want {:016x} got {:016x}; 10^ want {:016x} got {:016x}", x.to_bits(), fl.to_bits(), got_fl.to_bits(), want.to_bits(), got.to_bits()));
                    }
                }
                *counts.entry("MOD").or_default() += 1;
            }
            other => panic!("unknown row type {other}"),
        }
    }
    eprintln!("rows {counts:?}, max ante {max_ante}, NaN rows {nan_rows}");
    assert!(
        bad.is_empty(),
        "{} divergences, first 400:\n{}",
        bad.len(),
        bad.iter().take(400).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(max_ante >= 45 && nan_rows > 0);
}
