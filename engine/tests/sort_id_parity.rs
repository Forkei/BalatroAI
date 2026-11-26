//! Creation-order (`Card.sort_id`) parity for every random pick over jokers
//! and consumables.
//!
//! Lua's `pseudorandom_element` sorts Card candidates by `sort_id`
//! (misc_functions.lua:253-268) and `pseudoshuffle` pre-sorts by it
//! (:206-217); `sort_id` is the global Card-construction counter
//! (card.lua:24). So WHO a pick selects depends on when each Card was
//! created, not on which slot it sits in. This test replays the oracle's
//! action traces (tools/sort_id_parity/gen_vectors.lua, the REAL game) where
//! slot order != creation order — jokers reordered, bought out of shop order,
//! interleaved with booster-pack cards, copies appended, Amber Acorn
//! shuffles — through `balatro_engine::game::Game`, and requires after EVERY
//! action: identical keys / editions / debuffs AND identical dense creation
//! ranks of every joker and consumable (so the engine's sort_id model itself
//! is checked, not only the pick results).
//!
//! Every row that fires a random pick carries the candidate pool
//! (`KIND/slot:rank,...` in slot order, ranks = creation ranks BEFORE the
//! action). The test asserts for each such row that
//!   * the pool is NOT in creation order (an identity pick proves nothing),
//!   * the engine's own pre-action ranks of those slots equal the oracle's.
//!
//! Fixture row: SI scenario seed action state dollars hands_left joker_slots
//! cons_slots hand_size jokers consumables pick   (see the generator header).

use balatro_engine::card::Edition;
use balatro_engine::game::{Game, State};
use std::collections::BTreeMap;

fn state_name(g: &Game) -> String {
    match g.state {
        State::BlindSelect => "BLIND_SELECT".into(),
        State::SelectingHand => "SELECTING_HAND".into(),
        State::RoundEval => "ROUND_EVAL".into(),
        State::Shop => "SHOP".into(),
        State::GameOver => "GAME_OVER".into(),
        State::PackOpen => match g.pack.as_ref().map(|p| p.kind) {
            Some("Arcana") => "TAROT_PACK".into(),
            Some("Celestial") => "PLANET_PACK".into(),
            Some("Spectral") => "SPECTRAL_PACK".into(),
            Some("Standard") => "STANDARD_PACK".into(),
            Some("Buffoon") => "BUFFOON_PACK".into(),
            other => panic!("pack kind {other:?}"),
        },
    }
}

/// Dense creation rank (1-based) of every element, by `sort_id`.
fn dense_ranks(ids: &[u64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|&i| ids[i]);
    let mut rank = vec![0; ids.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r + 1;
    }
    rank
}

fn joker_ranks(g: &Game) -> Vec<usize> {
    dense_ranks(&g.jokers.iter().map(|j| j.sort_id).collect::<Vec<_>>())
}

fn consumable_ranks(g: &Game) -> Vec<usize> {
    dense_ranks(&g.consumables.iter().map(|c| c.sort_id).collect::<Vec<_>>())
}

fn fmt_g(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn jokers_str(g: &Game) -> String {
    if g.jokers.is_empty() {
        return "~".into();
    }
    let rk = joker_ranks(g);
    (0..g.jokers.len())
        .map(|i| {
            let j = &g.jokers[i];
            let key = g
                .joker_meta
                .get(i)
                .map(|m| m.key.clone())
                .unwrap_or_else(|| j.kind.key().to_string());
            let ed = match j.edition {
                None => "-",
                Some(Edition::Foil) => "foil",
                Some(Edition::Holo) => "holo",
                Some(Edition::Polychrome) => "polychrome",
                Some(Edition::Negative) => "negative",
            };
            format!("{key}:{ed}:{}:{}", j.debuff as u8, rk[i])
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn consumables_str(g: &Game) -> String {
    if g.consumables.is_empty() {
        return "~".into();
    }
    let rk = consumable_ranks(g);
    (0..g.consumables.len())
        .map(|i| {
            let c = &g.consumables[i];
            format!("{}:{}:{}", c.key, if c.negative { "negative" } else { "-" }, rk[i])
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn positions(arg: &str) -> Vec<usize> {
    arg.split('.').map(|p| p.parse::<usize>().unwrap() - 1).collect()
}

fn col_matches(got: &str, want: &str) -> bool {
    got == want
        || matches!((got.parse::<f64>(), want.parse::<f64>()), (Ok(a), Ok(b)) if a == b)
}

/// Validate a row's pick pool against the engine's PRE-action ranks; returns
/// the pick kind.
fn check_pool(g: &Game, pick: &str, ctx: &str, failures: &mut Vec<String>) -> String {
    let (kind, list) = pick.split_once('/').expect("pick = KIND/slot:rank,...");
    let ranks = if kind == "PERKEO" { consumable_ranks(g) } else { joker_ranks(g) };
    let mut seq: Vec<usize> = Vec::new();
    for item in list.split(',') {
        let (slot, rank) = item.split_once(':').unwrap();
        let (slot, rank): (usize, usize) = (slot.parse().unwrap(), rank.parse().unwrap());
        seq.push(rank);
        match ranks.get(slot) {
            Some(&r) if r == rank => {}
            other => failures.push(format!(
                "[{ctx}] pool {kind} slot {slot}: oracle creation rank {rank}, engine {other:?}"
            )),
        }
    }
    assert!(
        seq.len() >= 2 && seq.windows(2).any(|w| w[1] < w[0]),
        "[{ctx}] fixture pick pool is in creation order (proves nothing): {pick}"
    );
    kind.to_string()
}

#[test]
fn sort_id_picks_match_oracle() {
    let fixture = include_str!("fixtures/sort_id_vectors.tsv");
    let mut failures: Vec<String> = Vec::new();
    let mut g: Option<Game> = None;
    let mut rows = 0usize;
    let mut picks: BTreeMap<String, usize> = BTreeMap::new();
    let mut scenarios: BTreeMap<String, usize> = BTreeMap::new();

    for line in fixture.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 13, "bad column count: {line}");
        let (scen, seed, action) = (f[1], f[2], f[3]);
        let ctx = format!("{scen} {seed} #{rows} {action}");
        let mut parts = action.splitn(2, ':');
        let verb = parts.next().unwrap();
        let arg = parts.next();

        // Pool check happens BEFORE the action (ranks are pre-action).
        if f[12] != "-" {
            let kind = check_pool(g.as_ref().expect("pick before start"), f[12], &ctx, &mut failures);
            *picks.entry(kind).or_default() += 1;
        }

        match verb {
            "start" => {
                let boss = arg.filter(|b| *b != "-");
                g = Some(Game::new_run_forced_boss(seed, boss));
            }
            _ => {
                let gm = g.as_mut().expect("action before start");
                match verb {
                    "craft_joker" => gm.debug_add_joker(arg.unwrap(), None),
                    "craft_consumable" => gm.debug_add_consumable(arg.unwrap()),
                    "set_dollars" => gm.dollars = arg.unwrap().parse().unwrap(),
                    "set_prob" => gm.prob_normal = arg.unwrap().parse().unwrap(),
                    "move_joker" => {
                        let (a, b) = arg.unwrap().split_once('.').unwrap();
                        assert!(
                            gm.move_joker(a.parse().unwrap(), b.parse().unwrap()),
                            "[{ctx}] move_joker refused"
                        );
                    }
                    "select_blind" => gm.select_blind(),
                    "play" => {
                        gm.blind.as_mut().unwrap().chips = 0.0;
                        gm.play(positions(arg.unwrap()));
                    }
                    "play_live" => {
                        gm.blind.as_mut().unwrap().chips = 1e300;
                        gm.play(positions(arg.unwrap()));
                    }
                    "cash_out" => gm.cash_out(),
                    "end_shop" => gm.end_shop(),
                    "reroll" => assert!(gm.reroll(), "[{ctx}] reroll refused"),
                    "sell_joker" => assert!(
                        gm.sell_joker(arg.unwrap().parse().unwrap()),
                        "[{ctx}] sell_joker refused"
                    ),
                    "buy_joker" => assert!(
                        gm.buy_joker(arg.unwrap().parse().unwrap()),
                        "[{ctx}] buy_joker refused"
                    ),
                    "buy_consumable" => assert!(
                        gm.buy_consumable(arg.unwrap().parse().unwrap()),
                        "[{ctx}] buy_consumable refused"
                    ),
                    "buy_pack" => assert!(
                        gm.buy_pack(arg.unwrap().parse().unwrap()),
                        "[{ctx}] buy_pack refused"
                    ),
                    "pack_pick" => assert!(
                        gm.pack_pick(arg.unwrap().parse().unwrap(), vec![]),
                        "[{ctx}] pack_pick refused"
                    ),
                    "pack_skip" => gm.pack_skip(),
                    "use_consumable" => assert!(
                        gm.use_consumable(arg.unwrap().parse().unwrap(), vec![]),
                        "[{ctx}] use_consumable refused"
                    ),
                    v => panic!("unknown action {v}"),
                }
            }
        }

        let gm = g.as_mut().unwrap();
        let got = [
            state_name(gm),
            fmt_g(gm.dollars),
            gm.hands_left.to_string(),
            gm.joker_slots.to_string(),
            gm.consumable_slots.to_string(),
            gm.hand_size.to_string(),
            jokers_str(gm),
            consumables_str(gm),
        ];
        const COLS: [&str; 8] = [
            "state", "dollars", "hands_left", "joker_slots", "cons_slots", "hand_size",
            "jokers", "consumables",
        ];
        for (ci, (gc, wc)) in got.iter().zip(&f[4..12]).enumerate() {
            if !col_matches(gc, wc) {
                failures.push(format!("[{ctx}] {}: oracle={wc} engine={gc}", COLS[ci]));
            }
        }
        *scenarios.entry(scen.to_string()).or_default() += 1;
        rows += 1;
        if failures.len() > 40 {
            break;
        }
    }

    eprintln!("sort_id parity: {rows} rows; picks by kind: {picks:?}; rows by scenario: {scenarios:?}");
    assert!(
        failures.is_empty(),
        "{} sort_id parity failures (first 40):\n{}",
        failures.len(),
        failures.join("\n")
    );
    // Coverage floors (each pick row was asserted non-identity above).
    let need = [
        ("CRIMSON", 12),
        ("MADNESS", 6),
        ("INVISIBLE", 4),
        ("ANKH", 3),
        ("WHEEL", 4),
        ("ECTOPLASM", 2),
        ("HEX", 2),
        ("PERKEO", 12),
        ("AMBER", 2),
    ];
    for (kind, min) in need {
        let n = picks.get(kind).copied().unwrap_or(0);
        assert!(n >= min, "{kind}: only {n} non-identity picks in the fixture (need >= {min})");
    }
    assert!(rows >= 600, "fixture unexpectedly small: {rows} rows");
}

// ---------------------------------------------------------------------------
// Playing cards created in the shop / Standard packs
// ---------------------------------------------------------------------------
//
// A playing card sitting in the shop (Magic Trick / Illusion stock) or in an
// opened Standard pack is already a constructed Card: its sort_id is fixed when
// the shop / pack is FILLED and buying / picking keeps it. Everything that
// orders playing cards by sort_id (the deck's pseudoshuffle pre-sort at every
// blind start, The Hook / Cerulean Bell / random_destroy picks, the Idol / Mail
// / Castle pools) therefore sees CREATION order. Fixture
// tests/fixtures/sort_id_playing_vectors.tsv (tools/sort_id_parity/
// gen_playing_vectors.lua, the REAL game):
//   SP scenario seed action state dollars deck_order hand
// deck_order = every playing card by sort_id as front:enh:edition:seal ('='
// when unchanged since the previous row of the scenario); hand = dealt hand.

fn pc_seal(s: Option<balatro_engine::card::Seal>) -> &'static str {
    use balatro_engine::card::Seal;
    match s {
        None => "-",
        Some(Seal::Gold) => "Gold",
        Some(Seal::Red) => "Red",
        Some(Seal::Blue) => "Blue",
        Some(Seal::Purple) => "Purple",
    }
}

fn pc_enh(e: balatro_engine::card::Enhancement) -> &'static str {
    use balatro_engine::card::Enhancement as E;
    match e {
        E::None => "c_base",
        E::Bonus => "m_bonus",
        E::Mult => "m_mult",
        E::Wild => "m_wild",
        E::Glass => "m_glass",
        E::Steel => "m_steel",
        E::Stone => "m_stone",
        E::Gold => "m_gold",
        E::Lucky => "m_lucky",
    }
}

fn pc_front(c: &balatro_engine::card::Card) -> String {
    format!(
        "{}_{}",
        balatro_engine::deck::suit_letter(c.suit),
        balatro_engine::deck::rank_letter(c.id)
    )
}

fn deck_order_str(g: &Game) -> String {
    let mut all: Vec<&balatro_engine::card::Card> = g
        .deck
        .cards
        .iter()
        .chain(g.hand.iter())
        .chain(g.discard_pile.iter())
        .collect();
    all.sort_by_key(|c| c.sort_id);
    all.iter()
        .map(|c| {
            let ed = match c.edition {
                None => "-",
                Some(Edition::Foil) => "foil",
                Some(Edition::Holo) => "holo",
                Some(Edition::Polychrome) => "polychrome",
                Some(Edition::Negative) => "negative",
            };
            format!("{}:{}:{}:{}", pc_front(c), pc_enh(c.enhancement), ed, pc_seal(c.seal))
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn hand_front_str(g: &Game) -> String {
    if g.hand.is_empty() {
        return "~".into();
    }
    g.hand.iter().map(pc_front).collect::<Vec<_>>().join(";")
}

#[test]
fn playing_card_creation_ids_match_oracle() {
    let fixture = include_str!("fixtures/sort_id_playing_vectors.tsv");
    let mut failures: Vec<String> = Vec::new();
    let mut g: Option<Game> = None;
    let mut rows = 0usize;
    let mut prev_want = String::new(); // oracle deck_order (resolved) of the previous row
    let mut non_newest: BTreeMap<String, usize> = BTreeMap::new();
    let mut scenarios: BTreeMap<String, usize> = BTreeMap::new();

    for line in fixture.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 8, "bad column count: {line}");
        let (scen, seed, action) = (f[1], f[2], f[3]);
        let ctx = format!("{scen} {seed} #{rows} {action}");
        let mut parts = action.splitn(2, ':');
        let verb = parts.next().unwrap();
        let arg = parts.next();

        if verb == "start" {
            g = Some(Game::new_run(seed));
            prev_want.clear();
        } else {
            let gm = g.as_mut().expect("action before start");
            match verb {
                "select_blind" => gm.select_blind(),
                "play" => {
                    gm.blind.as_mut().unwrap().chips = 0.0;
                    gm.play(positions(arg.unwrap()));
                }
                "cash_out" => gm.cash_out(),
                "end_shop" => gm.end_shop(),
                "set_dollars" => gm.dollars = arg.unwrap().parse().unwrap(),
                "force_voucher" => gm.voucher = arg.unwrap().to_string(),
                "buy_voucher" => assert!(gm.buy_voucher(), "[{ctx}] buy_voucher refused"),
                "reroll" => assert!(gm.reroll(), "[{ctx}] reroll refused"),
                "buy_playing" => assert!(
                    gm.buy_playing_card(arg.unwrap().parse().unwrap()),
                    "[{ctx}] buy_playing refused"
                ),
                "buy_pack" => assert!(
                    gm.buy_pack(arg.unwrap().parse().unwrap()),
                    "[{ctx}] buy_pack refused"
                ),
                "pack_pick" => assert!(
                    gm.pack_pick(arg.unwrap().parse().unwrap(), vec![]),
                    "[{ctx}] pack_pick refused"
                ),
                "pack_skip" => gm.pack_skip(),
                v => panic!("unknown action {v}"),
            }
        }
        let gm = g.as_ref().unwrap();
        let engine_deck = deck_order_str(gm);
        let want_deck = if f[6] == "=" { prev_want.clone() } else { f[6].to_string() };

        for (name, got, want) in [
            ("state", state_name(gm), f[4].to_string()),
            ("dollars", fmt_g(gm.dollars), f[5].to_string()),
            ("deck_order", engine_deck.clone(), want_deck.clone()),
            ("hand", hand_front_str(gm), f[7].to_string()),
        ] {
            if !col_matches(&got, &want) {
                failures.push(format!("[{ctx}] {name}: oracle={want} engine={got}"));
            }
        }

        // Count acquisitions whose creation id is NOT the newest: the new card
        // sorts before a card acquired earlier (purchase order != creation
        // order). Cells are compared as multisets (duplicates are possible).
        if matches!(verb, "buy_playing" | "pack_pick") && want_deck != prev_want {
            let old: Vec<&str> = prev_want.split(';').collect();
            let new: Vec<&str> = want_deck.split(';').collect();
            let count = |v: &[&str], c: &str| v.iter().filter(|x| **x == c).count();
            if let Some(pos) = new.iter().position(|c| count(&new, c) > count(&old, c))
                && pos + 1 != new.len()
            {
                *non_newest.entry(verb.to_string()).or_default() += 1;
            }
        }
        prev_want = want_deck;
        *scenarios.entry(scen.to_string()).or_default() += 1;
        rows += 1;
        if failures.len() > 40 {
            break;
        }
    }

    eprintln!(
        "playing-card sort_id parity: {rows} rows; acquisitions that sort before an earlier-acquired card: {non_newest:?}; rows by scenario: {scenarios:?}"
    );
    assert!(
        failures.is_empty(),
        "{} playing-card sort_id failures (first 40):\n{}",
        failures.len(),
        failures.join("\n")
    );
    // The fixture must really exercise purchase order != creation order.
    let n = non_newest.get("buy_playing").copied().unwrap_or(0);
    assert!(n >= 6, "too few out-of-creation-order shop playing-card buys: {non_newest:?}");
    assert!(rows >= 500, "fixture unexpectedly small: {rows} rows");
}
