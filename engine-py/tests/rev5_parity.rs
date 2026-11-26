//! Env revision 5, content: tier-2 vouchers and discovered skip tags reachable through
//! `unlock_mode`, the boss-reroll action, and the post-boss shop's next boss / tags,
//! against the REAL game.
//!
//! Fixture `engine/tests/fixtures/rev5_vectors.tsv` is produced by
//! `tools/rev5_parity/gen_vectors.lua` (the headless LuaJIT oracle running the verbatim game
//! code; header of that file documents the row). A fully unlocked profile is exactly what the
//! real `G.FUNCS.unlock_all` leaves (every center unlocked and discovered); a fresh one is the
//! boot state. This test replays the same action tokens and requires every column of every row
//! to match: the money, ante, boss, the 'boss' RNG stream (its stored value), the bosses_used
//! counts, the redeemed vouchers, the shop's vouchers and cards, the offered skip tags and the
//! ante's Orbital hands.
//!
//! The `full` / `fresh` profiles are built through `EnvCore` at `obs_version` 5 with
//! `unlock_mode` Full / Fresh, so the test proves the ENV's profile mapping, not just the
//! engine's gate. "Teeth": the same replay through the revision-4 env (no tier-2 vouchers, no
//! discovered tags) and through a deliberately wrong boss-reroll step must FAIL on the same
//! fixture, otherwise the fixture would not prove the change.

use balatro_engine::game::{Game, State};
use balatro_engine::item_gen::GenCard;
use balatro_env::core::{EnvConfig, EnvCore, UnlockMode};
use std::collections::{BTreeMap, BTreeSet};

const FIXTURE: &str = include_str!("../../engine/tests/fixtures/rev5_vectors.tsv");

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

fn ed_str(e: Option<balatro_engine::item_gen::Edition>) -> &'static str {
    e.map(|e| e.as_str()).unwrap_or("-")
}

fn shop_cell(c: &GenCard) -> String {
    let front = if c.center_key == "c_base" || c.center_key.starts_with("m_") {
        c.front_key.as_deref().unwrap_or("-")
    } else {
        "-"
    };
    format!("{}:{}:{}:{}", c.center_key, front, ed_str(c.edition), c.cost)
}

/// What the replay changes about the engine, to show the fixture has teeth.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum How {
    /// The env at revision 5 (the behaviour under test).
    Rev5,
    /// The same profile through the revision-4 env: no tier-2 vouchers, no discovered tags.
    Rev4Env,
    /// Revision-5 unlocks but an EMPTY discovered set (the tag pool of before).
    NoDiscovered,
    /// A boss reroll that draws the 'boss' stream one extra time.
    BossRerollExtraDraw,
}

struct Report {
    rows: usize,
    failures: Vec<String>,
    /// group name (scenario prefix) -> rows
    scen_rows: BTreeMap<String, usize>,
    /// tier-2 voucher keys seen in a shop, per profile ('full' / 'fresh' / 'sub')
    tier2_in_shop: BTreeMap<String, BTreeSet<String>>,
    /// skip tags offered at a blind-select screen, per profile
    tags_offered: BTreeMap<String, BTreeSet<String>>,
    paid_rerolls: usize,
    rerolls_with_stream: usize,
    orbital_peeks: usize,
    orbital_tags_seen: usize,
}

fn tier2_keys() -> BTreeSet<&'static str> {
    balatro_env::catalog::unlockable_voucher_keys().iter().copied().collect()
}

fn new_game(profile: &str, seed: &str, boss: Option<&str>, how: How) -> Game {
    let mode = match profile {
        "full" => Some(UnlockMode::Full),
        "fresh" => Some(UnlockMode::Fresh),
        _ => None,
    };
    if let Some(mode) = mode {
        let v = if how == How::Rev4Env { 4 } else { 5 };
        let mut cfg = EnvConfig::default().with_obs_version(v);
        cfg.unlock_mode = mode;
        cfg.force_boss = boss.map(str::to_string);
        let mut env = EnvCore::new(cfg);
        env.reset(seed);
        let mut g = env.game;
        if how == How::NoDiscovered {
            // rebuild with the same unlocks and no discovered set
            let extra = g.item_ctx.unlocked_extra.clone();
            g = Game::new_run_profile_deck(seed, boss, extra, Default::default(), 1, 0, None);
        }
        return g;
    }
    let rest = profile.strip_prefix("sub=").expect("profile");
    let (u, d) = rest.split_once('|').unwrap();
    let set = |s: &str| -> std::collections::HashSet<String> {
        s.split('+').filter(|x| !x.is_empty()).map(str::to_string).collect()
    };
    Game::new_run_profile_deck(seed, boss, set(u), set(d), 1, 0, None)
}

fn replay(only: Option<&str>, how: How) -> Report {
    let mut rep = Report {
        rows: 0,
        failures: Vec::new(),
        scen_rows: BTreeMap::new(),
        tier2_in_shop: BTreeMap::new(),
        tags_offered: BTreeMap::new(),
        paid_rerolls: 0,
        rerolls_with_stream: 0,
        orbital_peeks: 0,
        orbital_tags_seen: 0,
    };
    let tier2 = tier2_keys();
    let mut g: Option<Game> = None;
    let mut profile = String::new();
    let mut prev_state_boss_stream: Option<f64> = None;
    for line in FIXTURE.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 19, "bad column count ({}): {line}", f.len());
        let (scen, seed, action) = (f[1], f[2], f[3]);
        if only.is_some_and(|o| !scen.contains(o)) {
            continue;
        }
        let ctx = format!("{scen} {seed} #{} {action}", rep.rows);
        let (verb, arg) = match action.split_once(':') {
            Some((v, a)) => (v, Some(a)),
            None => (action, None),
        };
        if verb == "start" {
            let mut p = arg.unwrap().splitn(3, ':');
            let (sd, boss, prof) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
            assert_eq!(sd, seed);
            profile = prof.split('=').next().unwrap().to_string();
            g = Some(new_game(prof, seed, (boss != "-").then_some(boss), how));
            prev_state_boss_stream = None;
        } else {
            let gm = g.as_mut().expect("action before start");
            match verb {
                "give_voucher" => gm.debug_give_voucher(arg.unwrap()),
                "set_dollars" => gm.dollars = arg.unwrap().parse().unwrap(),
                "force_tags" => {
                    let (a, b) = arg.unwrap().split_once(',').unwrap();
                    gm.tag_small = a.to_string();
                    gm.tag_big = b.to_string();
                }
                "skip" => gm.skip_blind(),
                "select_blind" => gm.select_blind(),
                "play" => {
                    gm.blind.as_mut().unwrap().chips = 0.0;
                    gm.play(vec![0, 1, 2, 3, 4]);
                }
                "cash_out" => gm.cash_out(),
                "end_shop" => gm.end_shop(),
                "reroll" => assert!(gm.reroll(), "[{ctx}] reroll refused"),
                "buy_voucher" => assert!(
                    gm.buy_voucher_at(arg.unwrap().parse().unwrap()),
                    "[{ctx}] buy_voucher refused"
                ),
                "reroll_boss" => {
                    assert!(gm.can_reroll_boss(), "[{ctx}] the real button is on, the engine says no");
                    if how == How::BossRerollExtraDraw {
                        // a wrong redraw: one extra 'boss' draw before the real one
                        gm.rng.pseudoseed("boss");
                    }
                    assert!(gm.reroll_boss(), "[{ctx}] reroll_boss refused");
                    rep.paid_rerolls += 1;
                }
                "can_reroll" => {
                    let want = arg.unwrap() == "1";
                    if gm.can_reroll_boss() != want {
                        rep.failures.push(format!(
                            "[{ctx}] can_reroll_boss: oracle button={want} engine={}",
                            gm.can_reroll_boss()
                        ));
                    }
                }
                "run_info" => {
                    // The Run Info tab draws the ante's orbital hands in the real game. The
                    // engine's look-ahead must name the same hands without advancing anything.
                    let before = gm.rng.digest();
                    let shown = gm.orbital_choices_shown();
                    assert_eq!(before, gm.rng.digest(), "[{ctx}] the orbital look-ahead advanced the RNG");
                    let want: Vec<&str> = f[17].split(',').collect();
                    let got: Vec<&str> = shown.iter().map(|h| h.name()).collect();
                    if got != want {
                        rep.failures.push(format!("[{ctx}] orbital look-ahead: oracle={want:?} engine={got:?}"));
                    }
                    rep.orbital_peeks += 1;
                }
                v => panic!("unknown action {v}"),
            }
        }

        let gm = g.as_ref().unwrap();
        let tags: String = if gm.tags.is_empty() {
            "-".into()
        } else {
            gm.tags.iter().map(|t| t.key.as_str()).collect::<Vec<_>>().join(",")
        };
        let (vouchers, shop) = if gm.state == State::Shop {
            let s = gm.shop.as_ref().unwrap();
            (
                s.voucher.iter().chain(s.extra_vouchers.iter()).map(|v| format!("{}:{}", v.center_key, v.cost)).collect::<Vec<_>>().join(";"),
                s.jokers.iter().map(shop_cell).collect::<Vec<_>>().join(";"),
            )
        } else {
            ("-".to_string(), "-".to_string())
        };
        let used: Vec<&str> = {
            let mut v: Vec<&str> = gm.item_ctx.used_vouchers.iter().map(|s| s.as_str()).collect();
            v.sort_unstable();
            v
        };
        let bosses_used: Vec<String> = gm
            .item_ctx
            .bosses_used
            .iter()
            .filter(|(_, &n)| n > 0)
            .map(|(k, n)| format!("{k}={n}"))
            .collect();
        let stream = gm.rng.stream_value("boss");
        let orbital = if gm.orbital_drawn() {
            gm.orbital_choices.iter().map(|h| h.name()).collect::<Vec<_>>().join(",")
        } else {
            "-,-,-".to_string()
        };
        let got: [(&str, String); 15] = [
            ("state", state_name(gm).to_string()),
            ("dollars", fmt_g(gm.dollars)),
            ("ante", gm.ante.to_string()),
            ("on_deck", format!("{:?}", gm.blind_on_deck)),
            ("boss", gm.boss.clone()),
            ("rerolled", (gm.boss_rerolled as u8).to_string()),
            ("boss_stream", stream.map(|v| format!("{v}")).unwrap_or("-".into())),
            ("bosses_used", if bosses_used.is_empty() { "-".into() } else { bosses_used.join(";") }),
            ("used_vouchers", if used.is_empty() { "-".into() } else { used.join(",") }),
            ("shop_vouchers", vouchers.clone()),
            ("tag_small", gm.tag_small.clone()),
            ("tag_big", gm.tag_big.clone()),
            ("tags", tags),
            ("orbital", orbital),
            ("shop", shop),
        ];
        let want_cols = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
        for ((name, gc), &wi) in got.iter().zip(want_cols.iter()) {
            // the 'run_info' row's orbital column is the DRAWN state in the oracle; the engine
            // has not drawn yet (it draws when the blind-select screen is built), checked above
            if verb == "run_info" && *name == "orbital" {
                continue;
            }
            let wc = f[wi];
            if !col_matches(gc, wc) {
                rep.failures.push(format!("[{ctx}] {name}: oracle={wc} engine={gc}"));
            }
        }

        // coverage
        if gm.state == State::Shop {
            for v in vouchers.split(';').filter(|v| !v.is_empty()) {
                let k = v.split(':').next().unwrap();
                if tier2.contains(k) {
                    rep.tier2_in_shop.entry(profile.clone()).or_default().insert(k.to_string());
                }
            }
        }
        if gm.state == State::BlindSelect {
            rep.tags_offered.entry(profile.clone()).or_default().insert(gm.tag_small.clone());
            rep.tags_offered.entry(profile.clone()).or_default().insert(gm.tag_big.clone());
        }
        if verb == "reroll_boss" {
            if let (Some(b), Some(a)) = (prev_state_boss_stream, stream) {
                if a != b {
                    rep.rerolls_with_stream += 1;
                }
            }
        }
        if gm.tag_small == "tag_orbital" || gm.tag_big == "tag_orbital" {
            rep.orbital_tags_seen += 1;
        }
        prev_state_boss_stream = stream;
        *rep.scen_rows.entry(scen.to_string()).or_default() += 1;
        rep.rows += 1;
        if rep.failures.len() > 40 {
            break;
        }
    }
    rep
}

#[test]
fn rev5_matches_the_oracle() {
    let rep = replay(None, How::Rev5);
    eprintln!("rev5 parity: {} rows; rows by scenario: {:?}", rep.rows, rep.scen_rows);
    eprintln!("tier-2 vouchers seen in a shop: {:?}", rep.tier2_in_shop);
    eprintln!("tags offered: {:?}", rep.tags_offered);
    eprintln!(
        "paid boss rerolls {} (stream moved on {}), orbital look-aheads {}, rows with an Orbital tag on offer {}",
        rep.paid_rerolls, rep.rerolls_with_stream, rep.orbital_peeks, rep.orbital_tags_seen
    );
    assert!(rep.failures.is_empty(), "{} parity failures (first 40):\n{}", rep.failures.len(), rep.failures.join("\n"));
    assert!(rep.rows >= 7000, "fixture unexpectedly small: {}", rep.rows);

    // (a) a fully unlocked profile offers (almost) every tier-2 voucher, a fresh one none.
    let full = rep.tier2_in_shop.get("full").map(|s| s.len()).unwrap_or(0);
    assert!(full >= 12, "only {full} distinct tier-2 vouchers offered on the full profile");
    assert!(rep.tier2_in_shop.get("fresh").is_none(), "a tier-2 voucher was offered on a fresh profile");
    // (b) the five gated tags show up on the full profile only.
    let gated = ["tag_rare", "tag_negative", "tag_foil", "tag_holo", "tag_polychrome"];
    let full_tags = &rep.tags_offered["full"];
    for t in gated {
        assert!(full_tags.contains(t), "{t} never offered on the full profile");
        assert!(!rep.tags_offered["fresh"].contains(t), "{t} offered on a fresh profile");
    }
    // (c) paid rerolls happened and moved the boss stream; the post-boss Run Info look-ahead ran.
    assert!(rep.paid_rerolls >= 100 && rep.rerolls_with_stream >= 100, "{} {}", rep.paid_rerolls, rep.rerolls_with_stream);
    assert!(rep.orbital_peeks >= 50, "{}", rep.orbital_peeks);
}

/// Teeth: the same fixture must NOT be reproduced by the revision-4 env (no tier-2 vouchers, no
/// discovered tags), by a tag pool without the discovered set, or by a wrong boss reroll.
#[test]
fn rev5_fixture_has_teeth() {
    let r4 = replay(Some("vouch_"), How::Rev4Env);
    assert!(!r4.failures.is_empty(), "the revision-4 env reproduced the tier-2 voucher fixture");
    let r4t = replay(Some("tags_full"), How::Rev4Env);
    assert!(!r4t.failures.is_empty(), "the revision-4 env reproduced the discovered-tag fixture");
    let nd = replay(Some("tags_full"), How::NoDiscovered);
    assert!(!nd.failures.is_empty(), "an empty discovered set reproduced the full-profile tag fixture");
    let bad = replay(Some("reroll_"), How::BossRerollExtraDraw);
    assert!(!bad.failures.is_empty(), "a boss reroll with an extra stream draw reproduced the fixture");
}

// ---------------------------------------------------------------------------
// (f) The Psychic and Aura on face-down cards (rows R5P of rev5_play_vectors.tsv)
// ---------------------------------------------------------------------------

const PLAY_FIXTURE: &str = include_str!("../../engine/tests/fixtures/rev5_play_vectors.tsv");

fn front_key(c: &balatro_engine::card::Card) -> String {
    use balatro_engine::card::Suit::*;
    let s = match c.suit {
        Spades => 'S',
        Hearts => 'H',
        Clubs => 'C',
        Diamonds => 'D',
    };
    let r = match c.id {
        2..=9 => char::from(b'0' + c.id as u8),
        10 => 'T',
        11 => 'J',
        12 => 'Q',
        13 => 'K',
        _ => 'A',
    };
    format!("{s}_{r}")
}

fn card_edition_str(e: Option<balatro_engine::card::Edition>) -> &'static str {
    use balatro_engine::card::Edition::*;
    match e {
        None => "-",
        Some(Foil) => "foil",
        Some(Holo) => "holo",
        Some(Polychrome) => "polychrome",
        Some(Negative) => "negative",
    }
}

fn hand_str(g: &Game) -> String {
    let mut v: Vec<String> = g
        .hand
        .iter()
        .map(|c| format!("{}:{}:{}", front_key(c), card_edition_str(c.edition), if c.face_down { 'b' } else { 'f' }))
        .collect();
    v.sort();
    if v.is_empty() { "-".into() } else { v.join(",") }
}

struct PlayReport {
    rows: usize,
    failures: Vec<String>,
    /// plays of fewer than 5 cards under The Psychic that the env accepted
    short_psychic_plays: usize,
    aura_used: usize,
    aura_refused: usize,
}

fn replay_plays(only: Option<&str>, version: u8) -> PlayReport {
    use balatro_engine::hand_eval::HAND_TYPES;
    use balatro_env::core::Action;
    let mut rep = PlayReport { rows: 0, failures: Vec::new(), short_psychic_plays: 0, aura_used: 0, aura_refused: 0 };
    let mut env: Option<EnvCore> = None;
    for line in PLAY_FIXTURE.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 12, "bad column count ({}): {line}", f.len());
        assert_eq!(f[0], "R5P");
        let (scen, seed, action) = (f[1], f[2], f[3]);
        if only.is_some_and(|o| !scen.contains(o)) {
            continue;
        }
        let ctx = format!("{scen} {seed} #{} {action}", rep.rows);
        let (verb, arg) = match action.split_once(':') {
            Some((v, a)) => (v, Some(a)),
            None => (action, None),
        };
        let mut step_err: Option<String> = None;
        if verb == "start" {
            let mut p = arg.unwrap().splitn(2, ':');
            let (sd, boss) = (p.next().unwrap(), p.next().unwrap());
            let mut cfg = EnvConfig::default().with_obs_version(version);
            cfg.force_boss = (boss != "-").then(|| boss.to_string());
            let mut e = EnvCore::new(cfg);
            e.reset(sd);
            env = Some(e);
        } else {
            let e = env.as_mut().expect("action before start");
            let pos = |a: &str| -> Vec<usize> { a.split('.').map(|p| p.parse::<usize>().unwrap() - 1).collect() };
            let result: Result<(), String> = match verb {
                "select_blind" => e.step(&Action::SelectBlind).map(|_| ()),
                "play" => {
                    e.game.blind.as_mut().unwrap().chips = 0.0;
                    e.step(&Action::Play(pos(arg.unwrap()))).map(|_| ())
                }
                "play_live" => {
                    e.game.blind.as_mut().unwrap().chips = 1e300;
                    let p = pos(arg.unwrap());
                    let n = p.len();
                    let r = e.step(&Action::Play(p)).map(|_| ());
                    if r.is_ok() && n < 5 && e.config.force_boss.as_deref() == Some("bl_psychic") {
                        rep.short_psychic_plays += 1;
                    }
                    r
                }
                "discard" => e.step(&Action::Discard(pos(arg.unwrap()))).map(|_| ()),
                "cash_out" => e.step(&Action::CashOut).map(|_| ()),
                "end_shop" => e.step(&Action::EndShop).map(|_| ()),
                "craft_consumable" => {
                    e.game.debug_add_consumable(arg.unwrap());
                    Ok(())
                }
                "facedown" => {
                    let k: usize = arg.unwrap().parse().unwrap();
                    e.game.hand[k - 1].face_down = true;
                    Ok(())
                }
                "edition" => {
                    let k: usize = arg.unwrap().split(':').next().unwrap().parse().unwrap();
                    e.game.hand[k - 1].edition = Some(balatro_engine::card::Edition::Foil);
                    Ok(())
                }
                "aura" => {
                    let mut p = arg.unwrap().split(':');
                    let (slot, k, usable): (usize, usize, &str) =
                        (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap(), p.next().unwrap());
                    let before = (hand_str(&e.game), e.game.consumables.len());
                    let r = e.step(&Action::UseConsumable(slot - 1, vec![k - 1])).map(|_| ());
                    let changed = (hand_str(&e.game), e.game.consumables.len()) != before;
                    // what the real Use button decides: usable <=> something happens
                    if r.is_ok() && changed != (usable == "1") {
                        step_err = Some(format!("usable: oracle={usable} env changed state={changed}"));
                    }
                    if r.is_ok() {
                        if changed {
                            rep.aura_used += 1
                        } else {
                            rep.aura_refused += 1
                        }
                    }
                    r
                }
                v => panic!("unknown action {v}"),
            };
            if let Err(m) = result {
                step_err = Some(format!("env refused: {m}"));
            }
        }
        if let Some(m) = step_err {
            rep.failures.push(format!("[{ctx}] {m}"));
        }
        let g = &env.as_ref().unwrap().game;
        let played: u32 = HAND_TYPES.iter().map(|&h| g.levels.get(h).played).sum();
        let cons = if g.consumables.is_empty() {
            "-".to_string()
        } else {
            g.consumables.iter().map(|c| c.key.as_str()).collect::<Vec<_>>().join(",")
        };
        let got: [(&str, String); 8] = [
            ("state", state_name(g).to_string()),
            ("chips", fmt_g(g.chips)),
            ("hands_left", g.hands_left.to_string()),
            ("discards_left", g.discards_left.to_string()),
            ("hands_played", played.to_string()),
            ("aura_stream", g.rng.stream_value("aura").map(|v| format!("{v}")).unwrap_or("-".into())),
            ("hand", hand_str(g)),
            ("consumables", cons),
        ];
        for (ci, (name, gc)) in got.iter().enumerate() {
            let wc = f[4 + ci];
            if !col_matches(gc, wc) {
                rep.failures.push(format!("[{ctx}] {name}: oracle={wc} env={gc}"));
            }
        }
        rep.rows += 1;
        if rep.failures.len() > 40 {
            break;
        }
    }
    rep
}

#[test]
fn psychic_short_plays_and_aura_on_face_down_cards_match_the_oracle() {
    let rep = replay_plays(None, 5);
    eprintln!(
        "plays parity: {} rows, {} short Psychic plays accepted, Aura used {} / refused {}",
        rep.rows, rep.short_psychic_plays, rep.aura_used, rep.aura_refused
    );
    assert!(rep.failures.is_empty(), "{} failures:\n{}", rep.failures.len(), rep.failures.join("\n"));
    assert!(rep.rows >= 300);
    assert!(rep.short_psychic_plays >= 20, "{}", rep.short_psychic_plays);
    assert!(rep.aura_used >= 20 && rep.aura_refused >= 5, "{} {}", rep.aura_used, rep.aura_refused);
}

/// Teeth: the revision-4 env refuses a short play under The Psychic and an Aura aimed at a hidden
/// card that carries an edition, so it does not reproduce the oracle's rows.
#[test]
fn the_plays_fixture_has_teeth() {
    let r4 = replay_plays(Some("psychic"), 4);
    assert!(r4.failures.iter().any(|f| f.contains("env refused")), "revision 4 accepted a short Psychic play");
    let a4 = replay_plays(Some("aura"), 4);
    assert!(!a4.failures.is_empty(), "revision 4 reproduced the Aura rows on hidden cards");
}
