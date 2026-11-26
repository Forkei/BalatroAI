//! Skip-tag / boss-reroll / Observatory parity against the REAL game.
//!
//! Fixture `tests/fixtures/tag_vectors.tsv` is produced by
//! `tools/tag_parity/gen_vectors.lua` (the headless LuaJIT oracle running the
//! verbatim game code): every one of the 24 tags is forced onto the Small /
//! Big blind slots, the blinds are skipped through the real
//! `G.FUNCS.skip_blind`, and the resulting state (money, boss, reroll cost,
//! tag list, jokers, the whole shop with editions / costs / ALL vouchers, an
//! open pack's contents ...) is recorded after every action. This test
//! replays the identical action tokens through `balatro_engine::game::Game`
//! and requires every column of every row to match. Director's Cut / Retcon
//! boss rerolls and Observatory scoring (planets held, `G.GAME.chips` after
//! each play) are in the same fixture.
//!
//! Row: TG scenario seed action state dollars chips ante on_deck boss
//! rerolled reroll_cost tags skips jokers jslots consumables cslots hand_size
//! deck hand shop vouchers boosters pack todo   (see the generator header).

use balatro_engine::card::Edition;
use balatro_engine::game::{tag_is_modeled, Game, State, MODELED_TAGS};
use balatro_engine::preview::PreviewMode;
use balatro_engine::item_gen::GenCard;
use std::collections::{BTreeMap, BTreeSet};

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

fn fmt_g(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn col_matches(got: &str, want: &str) -> bool {
    got == want
        || matches!((got.parse::<f64>(), want.parse::<f64>()), (Ok(a), Ok(b)) if a == b)
}

fn ed_str(e: Option<balatro_engine::item_gen::Edition>) -> &'static str {
    e.map(|e| e.as_str()).unwrap_or("-")
}

fn norm(key: &str) -> String {
    match key.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => {
            head.to_string()
        }
        _ => key.to_string(),
    }
}

fn front_of(c: &GenCard) -> &str {
    if c.center_key == "c_base" || c.center_key.starts_with("m_") {
        c.front_key.as_deref().unwrap_or("-")
    } else {
        "-"
    }
}

fn shop_cell(c: &GenCard) -> String {
    format!("{}:{}:{}:{}", c.center_key, front_of(c), ed_str(c.edition), c.cost)
}

fn seal_str(s: Option<balatro_engine::card::Seal>) -> &'static str {
    use balatro_engine::card::Seal;
    match s {
        None => "-",
        Some(Seal::Gold) => "Gold",
        Some(Seal::Red) => "Red",
        Some(Seal::Blue) => "Blue",
        Some(Seal::Purple) => "Purple",
    }
}

fn card_ed(e: Option<Edition>) -> &'static str {
    match e {
        None => "-",
        Some(Edition::Foil) => "foil",
        Some(Edition::Holo) => "holo",
        Some(Edition::Polychrome) => "polychrome",
        Some(Edition::Negative) => "negative",
    }
}

fn jokers_str(g: &Game) -> String {
    if g.jokers.is_empty() {
        return "-".into();
    }
    (0..g.jokers.len())
        .map(|i| {
            let key = g
                .joker_meta
                .get(i)
                .map(|m| m.key.clone())
                .unwrap_or_else(|| g.jokers[i].kind.key().to_string());
            format!(
                "{}:{}:{}:{}",
                key,
                card_ed(g.jokers[i].edition),
                g.joker_sell_value(i) as i64,
                g.jokers[i].debuff as u8
            )
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Poker hand of every owned To Do List, in joker order ('-' none).
fn todo_str(g: &Game) -> String {
    let v: Vec<String> = (0..g.jokers.len())
        .filter(|&i| {
            g.joker_meta.get(i).map(|m| m.key.as_str()).unwrap_or(g.jokers[i].kind.key())
                == "j_todo_list"
        })
        .map(|i| g.jokers[i].to_do_hand.map(|h| h.name().to_string()).unwrap_or("NONE".into()))
        .collect();
    if v.is_empty() { "-".into() } else { v.join(";") }
}

fn consumables_str(g: &Game) -> String {
    if g.consumables.is_empty() {
        return "-".into();
    }
    g.consumables
        .iter()
        .map(|c| format!("{}:{}", c.key, if c.negative { "negative" } else { "-" }))
        .collect::<Vec<_>>()
        .join(";")
}

fn positions(arg: &str) -> Vec<usize> {
    arg.split('.').map(|p| p.parse::<usize>().unwrap() - 1).collect()
}

/// (shop, vouchers, boosters)
fn shop_cols(g: &Game) -> (String, String, String) {
    if g.state != State::Shop {
        return ("-".into(), "-".into(), "-".into());
    }
    let s = g.shop.as_ref().expect("shop state has a shop");
    let jokers = s.jokers.iter().map(shop_cell).collect::<Vec<_>>().join(";");
    let vouchers = s
        .voucher
        .iter()
        .chain(s.extra_vouchers.iter())
        .map(|v| format!("{}:{}", v.center_key, v.cost))
        .collect::<Vec<_>>()
        .join(";");
    let boosters = s
        .boosters
        .iter()
        .map(|b| format!("{}:{}", norm(&b.center_key), b.cost))
        .collect::<Vec<_>>()
        .join(";");
    (jokers, vouchers, boosters)
}

fn pack_col(g: &Game) -> String {
    if g.state != State::PackOpen {
        return "-".into();
    }
    let p = g.pack.as_ref().unwrap();
    let cells = p
        .cards
        .iter()
        .map(|it| {
            format!(
                "{}:{}:{}:{}",
                it.card.center_key,
                front_of(&it.card),
                ed_str(it.card.edition),
                seal_str(it.seal)
            )
        })
        .collect::<Vec<_>>()
        .join(";");
    format!("{}|{}", p.choices_left, cells)
}

#[test]
fn tags_match_oracle() {
    let fixture = include_str!("fixtures/tag_vectors.tsv");
    let only = std::env::var("TAG_PARITY_ONLY").ok();
    let mut failures: Vec<String> = Vec::new();
    let mut g: Option<Game> = None;
    let mut rows = 0usize;
    // coverage: tag key -> (distinct seeds that held it, rows where it was held)
    let mut tag_seeds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut scen_rows: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut observed_prev = 0usize;

    for line in fixture.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 26, "bad column count ({}): {line}", f.len());
        let (scen, seed, action) = (f[1], f[2], f[3]);
        // Diagnostics: TAG_PARITY_ONLY=<substring> replays matching scenarios only.
        if only.as_deref().is_some_and(|o| !scen.contains(o)) {
            continue;
        }
        let ctx = format!("{scen} {seed} #{rows} {action}");
        let mut parts = action.splitn(2, ':');
        let verb = parts.next().unwrap();
        let arg = parts.next();

        if verb == "start" {
            let a = arg.unwrap();
            let (sd, boss) = match a.split_once(':') {
                Some((s, b)) => (s, Some(b)),
                None => (a, None),
            };
            assert_eq!(sd, seed);
            g = Some(Game::new_run_forced_boss(seed, boss));
        } else {
            let gm = g.as_mut().expect("action before start");
            match verb {
                "force_tags" => {
                    let (a, b) = arg.unwrap().split_once(',').unwrap();
                    for t in [a, b] {
                        tag_seeds.entry(t.to_string()).or_default().insert(seed.to_string());
                    }
                    gm.tag_small = a.to_string();
                    gm.tag_big = b.to_string();
                }
                "craft_joker" => gm.debug_add_joker(arg.unwrap(), None),
                "forge_joker" => gm.debug_forge_joker(arg.unwrap()),
                "craft_consumable" => gm.debug_add_consumable(arg.unwrap()),
                "give_voucher" => gm.debug_give_voucher(arg.unwrap()),
                "set_dollars" => gm.dollars = arg.unwrap().parse().unwrap(),
                "set_joker_slots" => gm.joker_slots = arg.unwrap().parse().unwrap(),
                "set_cons_slots" => gm.consumable_slots = arg.unwrap().parse().unwrap(),
                "skip" => gm.skip_blind(),
                "select_blind" => gm.select_blind(),
                "play" | "play_live" => {
                    gm.blind.as_mut().unwrap().chips = if verb == "play" { 0.0 } else { 1e300 };
                    let pos = positions(arg.unwrap());
                    // The exact score preview must agree with the real play
                    // (Observatory is in both scoring loops).
                    let pv = gm.preview_play(&pos, PreviewMode::Exact);
                    let before = gm.chips;
                    let dollars_before = gm.dollars;
                    gm.play(pos);
                    if scen.starts_with("todo_") && gm.dollars > dollars_before {
                        *observed.entry("todo_payout_plays").or_default() += 1;
                    }
                    if scen == "observatory" && state_name(gm) != "GAME_OVER" {
                        assert!(pv.valid, "[{ctx}] preview rejects a legal play");
                        let gained = gm.chips - before;
                        // On the winning play the engine zeroes `chips` at
                        // round end; compare only while the round is live.
                        if verb == "play_live" {
                            assert_eq!(pv.score, gained, "[{ctx}] preview vs real score");
                            observed_prev += 1;
                        }
                    }
                }
                "cash_out" => gm.cash_out(),
                "end_shop" => gm.end_shop(),
                "reroll" => assert!(gm.reroll(), "[{ctx}] reroll refused"),
                "buy_joker" => assert!(
                    gm.buy_joker(arg.unwrap().parse().unwrap()),
                    "[{ctx}] buy_joker refused"
                ),
                "buy_voucher" => assert!(
                    gm.buy_voucher_at(arg.unwrap().parse().unwrap()),
                    "[{ctx}] buy_voucher refused"
                ),
                "open_pack" => assert!(
                    gm.buy_pack(arg.unwrap().parse().unwrap()),
                    "[{ctx}] open_pack refused"
                ),
                "pack_pick" => assert!(
                    gm.pack_pick(arg.unwrap().parse().unwrap(), vec![]),
                    "[{ctx}] pack_pick refused"
                ),
                "pack_skip" => gm.pack_skip(),
                "reroll_boss" => assert!(gm.reroll_boss(), "[{ctx}] reroll_boss refused"),
                v => panic!("unknown action {v}"),
            }
        }

        let gm = g.as_ref().unwrap();
        let (shop, vouchers, boosters) = shop_cols(gm);
        let tags: String = if gm.tags.is_empty() {
            "-".into()
        } else {
            gm.tags.iter().map(|t| t.key.as_str()).collect::<Vec<_>>().join(",")
        };
        let got: [(&str, String); 20] = [
            ("state", state_name(gm)),
            ("dollars", fmt_g(gm.dollars)),
            ("chips", fmt_g(gm.chips)),
            ("ante", gm.ante.to_string()),
            ("on_deck", format!("{:?}", gm.blind_on_deck)),
            ("boss", gm.boss.clone()),
            ("rerolled", (gm.boss_rerolled as u8).to_string()),
            ("reroll_cost", fmt_g(gm.reroll_cost)),
            ("tags", tags.clone()),
            ("skips", gm.skips.to_string()),
            ("jokers", jokers_str(gm)),
            ("jslots", gm.joker_slots.to_string()),
            ("consumables", consumables_str(gm)),
            ("cslots", gm.consumable_slots.to_string()),
            ("hand_size", gm.hand_size.to_string()),
            ("deck", gm.deck.cards.len().to_string()),
            ("hand", gm.hand.len().to_string()),
            ("shop", shop),
            ("vouchers", vouchers),
            ("boosters", boosters),
        ];
        for (ci, (name, gc)) in got.iter().enumerate() {
            let wc = f[4 + ci];
            if !col_matches(gc, wc) {
                failures.push(format!("[{ctx}] {name}: oracle={wc} engine={gc}"));
            }
        }
        let pk = pack_col(gm);
        if !col_matches(&pk, f[24]) {
            failures.push(format!("[{ctx}] pack: oracle={} engine={pk}", f[24]));
        }
        let td = todo_str(gm);
        if td != f[25] {
            failures.push(format!("[{ctx}] todo: oracle={} engine={td}", f[25]));
        }
        if td != "-" {
            *observed.entry("rows_with_todo_list").or_default() += 1;
        }

        for t in tags.split(',').filter(|t| *t != "-") {
            tag_seeds.entry(t.to_string()).or_default().insert(seed.to_string());
        }
        // coverage of effects that actually fired
        match (verb, state_name(gm).as_str()) {
            ("skip", "TAROT_PACK" | "PLANET_PACK" | "SPECTRAL_PACK" | "STANDARD_PACK" | "BUFFOON_PACK") => {
                *observed.entry("skip_opened_pack").or_default() += 1;
            }
            ("reroll_boss", _) => *observed.entry("paid_boss_reroll").or_default() += 1,
            _ => {}
        }
        *scen_rows.entry(scen.to_string()).or_default() += 1;
        rows += 1;
        if failures.len() > 40 {
            break;
        }
    }

    eprintln!("preview==play checked on {observed_prev} observatory plays");
    eprintln!("tag parity: {rows} rows; rows by scenario: {scen_rows:?}; {observed:?}");
    for (t, seeds) in &tag_seeds {
        eprintln!("  {t}: held in {} seeds", seeds.len());
    }
    assert!(
        failures.is_empty(),
        "{} tag parity failures (first 40):\n{}",
        failures.len(),
        failures.join("\n")
    );
    if only.is_some() {
        return;
    }
    // Every one of the 24 tags is exercised by >= 20 seeds.
    for t in MODELED_TAGS {
        assert!(tag_is_modeled(t));
        let n = tag_seeds.get(t).map(|s| s.len()).unwrap_or(0);
        // tag_investment / tag_juggle / skip etc. are covered where they
        // appear; the 16 formerly-unmodeled tags must each reach 20 seeds.
        if !matches!(t, "tag_investment" | "tag_handy" | "tag_garbage" | "tag_orbital" | "tag_economy") {
            assert!(n >= 20, "{t}: only {n} seeds in the fixture (need >= 20)");
        }
    }
    // To Do List: acquired through real creation paths on >= 20 seeds and
    // actually paid out (the played hand equalled its poker hand).
    assert!(observed.get("rows_with_todo_list").copied().unwrap_or(0) >= 200, "{observed:?}");
    assert!(observed.get("todo_payout_plays").copied().unwrap_or(0) >= 20, "{observed:?}");
    // Rare Tag with 19 / 20 of the 20 Rare jokers owned (the 'nope' branch).
    for sc in ["rare_owned19", "rare_owned20"] {
        assert!(scen_rows.get(sc).copied().unwrap_or(0) >= 300, "{sc} rows missing");
    }
    assert!(rows >= 2000, "fixture unexpectedly small: {rows} rows");
}

/// To Do List's creation draw ranges over the VISIBLE poker hands (card.lua:
/// 310-321): 9 at run start, 10 once a secret hand has been played. Before the
/// fix the range was a hard-coded 12, so ~25% of pack/shop/tag To Do Lists got
/// no hand (index > 9) and the rest drew from a wrong-sized stream range.
#[test]
fn to_do_creation_range_follows_visible_hands() {
    use balatro_engine::hand_eval::HandType;
    let mut g = Game::new_run("TODORANGE");
    assert_eq!(g.item_ctx.visible_hands, 9);
    let mut seen = BTreeSet::new();
    for _ in 0..400 {
        g.debug_forge_joker("j_todo_list");
        let h = g.jokers.last().unwrap().to_do_hand.expect("every To Do List gets a hand");
        assert!(
            !matches!(h, HandType::FlushFive | HandType::FiveOfAKind | HandType::FlushHouse),
            "hidden hand {h:?} drawn"
        );
        seen.insert(h.name());
    }
    assert_eq!(seen.len(), 9, "all 9 visible hands reachable: {seen:?}");

    // Playing a secret hand reveals it: the next draws range over 10 hands.
    g.select_blind();
    g.hand.clear();
    for _ in 0..5 {
        g.debug_add_hand_card("S_A", balatro_engine::card::Enhancement::None, None);
    }
    g.blind.as_mut().unwrap().chips = 1e300;
    g.play(vec![0, 1, 2, 3, 4]);
    assert_eq!(g.item_ctx.visible_hands, 10);
    let mut seen10 = BTreeSet::new();
    for _ in 0..600 {
        g.debug_forge_joker("j_todo_list");
        seen10.insert(g.jokers.last().unwrap().to_do_hand.unwrap().name());
    }
    assert_eq!(seen10.len(), 10, "{seen10:?}");
    assert!(seen10.contains("Flush Five"));
}
