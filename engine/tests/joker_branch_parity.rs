//! Joker-branch fidelity sweep: the engine against the real game, joker by
//! joker, context by context, through the WHOLE `Game` (not the scoring
//! helper): every one of the 150 jokers runs eleven scripted programs (a broad
//! scoring / shop battery, b rank / suit / seal shapes, c Blueprint / Brainstorm
//! chains, d editions, e round-end flows with a debuffed copy, s skip-blind,
//! f forced boss, u 39 consumables, o Oops! All 6s, p `probabilities.normal`
//! forced to 1000, r rich enhanced hands / Driver's License / first discards),
//! plus every boss blind twice (plain, and disabled mid-round) and the
//! hand-written `x.*` interaction scenarios (Dagger + Riff-raff, Mr. Bones,
//! Luchador / Chicot, Wheel with Oops!, Caino after each destroying consumable,
//! Campfire, Perkeo, copied To Do Lists, ...). After EVERY action the whole
//! observable state (round score, money, hand, jokers, consumables, hand levels,
//! tags, deck counts, ...) must equal the oracle's.
//!
//! One command regenerates the matrix: `tools/joker_branches/regen.sh`; the
//! coverage of the Lua branches it reaches is reported by
//! `luajit tools/joker_branches/matrix_report.lua`. Running this test with
//! `--features legacy_sweep_fixes` shows which scenarios each fix of the sweep
//! flips (the teeth of the fixture).
//!
//! Fixture: tests/fixtures/joker_branch_vectors.tsv, built by
//! `tools/joker_branches/regen.sh` (gen_vectors.lua drives the REAL game
//! headless; the Rust side is never read to build a program). Rows:
//!   T <n> <token>                         token dictionary
//!   S <id> <seed> <boss|-> <joker> <program> <n,n,n,...>   (index 0 = start)
//!   H <id> <hash,hash,...>                one 32-bit FNV-1a per observation
//! The observation text is rebuilt here (`observe`) and hashed; the number
//! format, field order and hash are the Lua generator's, byte for byte.
//!
//! Debugging a mismatch: `JB_FULL=<file>` replays a `--full` shard (rows
//! `ST <id> <idx> <token> <full observation>`, from
//! `luajit gen_vectors.lua --only <key> --programs <p> --full`) and prints the
//! first differing field. `JB_ONLY=<joker key>[,..]` restricts the replay.
//!
//! Token grammar: see tools/joker_branches/gen_vectors.lua.

use balatro_engine::card::{Card, Edition as CEdition, Enhancement, Seal, Suit};
use balatro_engine::deck::{rank_from_letter, suit_from_letter};
use balatro_engine::game::{BlindKind, Game, State};
use balatro_engine::hand_eval::HAND_TYPES;
use balatro_engine::item_gen::{center_set, Edition as GEdition};
use std::collections::BTreeMap;

/// `num` of the generator: integral and |x| < 1e15 -> integer text, else the
/// shortest round-tripping `d.ddde<exp>`.
fn fmt_num(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == x.trunc() && x.abs() < 1e15 {
        return format!("{}", x as i64);
    }
    format!("{:e}", x)
}

fn fnv32(s: &str) -> String {
    let mut h: u32 = 2166136261;
    for b in s.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    format!("{h:08x}")
}

fn state_name(g: &Game) -> &'static str {
    match g.state {
        State::BlindSelect => "BLIND_SELECT",
        State::SelectingHand => "SELECTING_HAND",
        State::RoundEval => "ROUND_EVAL",
        State::Shop => "SHOP",
        State::GameOver => "GAME_OVER",
        State::PackOpen => "PACK_OPEN",
    }
}

fn suit_letter(s: Suit) -> char {
    match s {
        Suit::Hearts => 'H',
        Suit::Diamonds => 'D',
        Suit::Clubs => 'C',
        Suit::Spades => 'S',
    }
}

fn enh_name(e: Enhancement) -> &'static str {
    match e {
        Enhancement::None => "-",
        Enhancement::Bonus => "bonus",
        Enhancement::Mult => "mult",
        Enhancement::Wild => "wild",
        Enhancement::Glass => "glass",
        Enhancement::Steel => "steel",
        Enhancement::Stone => "stone",
        Enhancement::Gold => "gold",
        Enhancement::Lucky => "lucky",
    }
}

fn cedition_name(e: Option<CEdition>) -> &'static str {
    match e {
        None => "-",
        Some(CEdition::Foil) => "foil",
        Some(CEdition::Holo) => "holo",
        Some(CEdition::Polychrome) => "polychrome",
        Some(CEdition::Negative) => "negative",
    }
}

fn seal_name(s: Option<Seal>) -> &'static str {
    match s {
        None => "-",
        Some(Seal::Red) => "Red",
        Some(Seal::Blue) => "Blue",
        Some(Seal::Gold) => "Gold",
        Some(Seal::Purple) => "Purple",
    }
}

fn card_obs(c: &Card) -> String {
    format!(
        "{}{}:{}:{}:{}:{}:{}:{}",
        suit_letter(c.suit),
        c.id,
        enh_name(c.enhancement),
        cedition_name(c.edition),
        seal_name(c.seal),
        if c.debuff { 1 } else { 0 },
        if c.face_down { 1 } else { 0 },
        fmt_num(c.perma_bonus)
    )
}

fn blind_text(g: &Game) -> String {
    if g.state != State::SelectingHand {
        return "-".into();
    }
    match g.blind.as_ref() {
        None => "-".into(),
        Some(b) => match &b.boss {
            Some(bo) => format!("{}{}", bo.name, if bo.disabled { "!" } else { "" }),
            None => match b.kind {
                BlindKind::Small => "Small Blind".into(),
                BlindKind::Big => "Big Blind".into(),
                BlindKind::Boss => "-".into(),
            },
        },
    }
}

/// The observation text (field order and formats are the generator's).
fn observe(g: &mut Game) -> String {
    if g.state == State::GameOver {
        // See gen_vectors.lua `observe`: after the run ends only these exist.
        return format!(
            "st=GAME_OVER|dol={}|chips={}|ante={}|rnd={}",
            fmt_num(g.dollars),
            fmt_num(g.chips),
            g.ante,
            g.round
        );
    }
    g.refresh_swashbuckler();
    let mut lv: Vec<String> = Vec::new();
    for h in HAND_TYPES {
        let e = g.levels.get(h);
        if e.level != 1 || e.played > 0 {
            lv.push(format!("{}={}/{}/{}", h.name(), e.level, e.played, e.played_this_round));
        }
    }
    let tags: Vec<String> = g.tags.iter().map(|t| t.key.clone()).collect();
    let hand: Vec<String> = g.hand.iter().map(card_obs).collect();
    let mut jk: Vec<String> = Vec::new();
    for i in 0..g.jokers.len() {
        let j = &g.jokers[i];
        let key = g.joker_meta.get(i).map(|m| m.key.clone()).unwrap_or_else(|| j.kind.key().to_string());
        jk.push(format!(
            "{}:{}:{}:{}:{}:{}:{}:{}",
            key,
            cedition_name(j.edition),
            fmt_num(g.joker_sell_value(i)),
            if j.debuff { 1 } else { 0 },
            if j.eternal { 1 } else { 0 },
            if j.perishable { fmt_num(j.perish_tally as f64) } else { "-".into() },
            if j.rental { 1 } else { 0 },
            j.to_do_hand.map(|h| h.name()).unwrap_or("-"),
        ));
    }
    let mut cons: Vec<String> = Vec::new();
    for i in 0..g.consumables.len() {
        let c = &g.consumables[i];
        cons.push(format!("{}:{}:{}", c.key, if c.negative { 1 } else { 0 }, fmt_num(g.consumable_sell_value(i))));
    }
    let list = |v: &Vec<String>, sep: &str| if v.is_empty() { "~".to_string() } else { v.join(sep) };
    let pc = g.deck.cards.len() + g.hand.len() + g.discard_pile.len();
    let parts = [
        format!("st={}", state_name(g)),
        format!("dol={}", fmt_num(g.dollars)),
        format!("chips={}", fmt_num(g.chips)),
        format!("hl={}", g.hands_left),
        format!("dl={}", g.discards_left),
        format!("hsz={}", g.hand_limit()),
        format!("js={}", g.joker_slots),
        format!("cs={}", g.consumable_slots),
        format!("ante={}", g.ante),
        format!("rnd={}", g.round),
        format!("pc={}", pc),
        format!("deck={}", g.deck.cards.len()),
        format!("disc={}", g.discard_pile.len()),
        format!("pn={}", fmt_num(g.prob_normal)),
        format!("rr={}", fmt_num(g.reroll_cost)),
        format!("bl={}", blind_text(g)),
        format!("lv={}", list(&lv, ",")),
        format!("tags={}", list(&tags, ",")),
        format!("hand={}", list(&hand, ";")),
        format!("jk={}", list(&jk, ";")),
        format!("cons={}", list(&cons, ";")),
    ];
    parts.join("|")
}

/// `ch_card_key` of challenge_custom.lua: `<suit><id>:<enhancement>:<edition>:<seal>:<debuff>`.
fn ch_card_key(c: &Card) -> String {
    format!(
        "{}{}:{}:{}:{}:{}",
        suit_letter(c.suit),
        c.id,
        enh_name(c.enhancement),
        cedition_name(c.edition),
        seal_name(c.seal),
        if c.debuff { 1 } else { 0 }
    )
}

fn ch_shop_cell(c: &balatro_engine::item_gen::GenCard) -> String {
    let mut key = c.center_key.clone();
    if let Some(f) = &c.front_key {
        key.push('/');
        key.push_str(f);
    }
    format!(
        "{}:{}:{}:{}:{}:{}",
        key,
        c.edition.map_or("-", |e| e.as_str()),
        c.cost,
        if c.eternal { 1 } else { 0 },
        if c.perishable { 1 } else { 0 },
        if c.rental { 1 } else { 0 }
    )
}

/// The challenge fields `CH_EXTRA` appends to every observation of the challenge family (see
/// tools/joker_branches/challenge_custom.lua): the signed hand size, `joker_rate`, inflation,
/// `bankrupt_at`, the pinned flags, the digests of the deck's order and multiset, the blind choices and
/// the next voucher (blind select only), the shop rows with cost and stickers (shop only).
fn challenge_extra(g: &Game) -> String {
    let list = |v: Vec<String>, sep: &str| if v.is_empty() { "~".to_string() } else { v.join(sep) };
    let mut parts: Vec<String> = Vec::new();
    parts.push(format!("rhs={}", g.hand_size));
    parts.push(format!("jr={}", fmt_num(g.item_ctx.joker_rate)));
    parts.push(format!("inf={}", fmt_num(g.item_ctx.inflation)));
    parts.push(format!("bk={}", fmt_num(g.bankrupt_at)));
    parts.push(format!(
        "pin={}",
        list(g.jokers.iter().map(|j| if j.pinned { "1" } else { "0" }.to_string()).collect(), ",")
    ));
    let order: Vec<String> = g.deck.cards.iter().map(ch_card_key).collect();
    let mut all: Vec<String> =
        g.deck.cards.iter().chain(g.hand.iter()).chain(g.discard_pile.iter()).map(ch_card_key).collect();
    all.sort();
    parts.push(format!("dko={}", fnv32(&order.join(";"))));
    parts.push(format!("dks={}", fnv32(&all.join(";"))));
    if g.state == State::BlindSelect {
        parts.push(format!("bt={},{},{}", g.tag_small, g.tag_big, g.boss));
        parts.push(format!("nv={}", if g.voucher.is_empty() { "-" } else { g.voucher.as_str() }));
    } else {
        parts.push("bt=-".to_string());
        parts.push("nv=-".to_string());
    }
    if g.state == State::Shop {
        let shop = g.shop.as_ref().unwrap();
        parts.push(format!("shop={}", list(shop.jokers.iter().map(ch_shop_cell).collect(), ";")));
        let vch: Vec<String> = shop
            .voucher
            .iter()
            .chain(shop.extra_vouchers.iter())
            .map(|v| format!("{}:{}", v.center_key, v.cost))
            .collect();
        parts.push(format!("vch={}", list(vch, ";")));
        let bst: Vec<String> = shop.boosters.iter().map(|b| format!("{}:{}", b.center_key, b.cost)).collect();
        parts.push(format!("bst={}", list(bst, ";")));
    } else {
        parts.push("shop=-".to_string());
        parts.push("vch=-".to_string());
        parts.push("bst=-".to_string());
    }
    parts.join("|")
}

fn positions(arg: &str) -> Vec<usize> {
    arg.split('.').filter(|s| !s.is_empty()).map(|p| p.parse::<usize>().unwrap() - 1).collect()
}

/// The selection the UI really holds: a Cerulean Bell `forced_selection` card
/// stays highlighted through `unhighlight_all` (cardarea.lua:201-206), so it
/// leads the highlighted list and the player's picks follow it (the env's
/// action masks force it too, preview.rs `Selectability`).
fn with_forced(g: &Game, mut pos: Vec<usize>) -> Vec<usize> {
    let mut v: Vec<usize> =
        (0..g.hand.len()).filter(|&i| g.hand[i].forced_selection && !pos.contains(&i)).collect();
    v.append(&mut pos);
    v.truncate(5); // highlighted_limit: later picks are refused (cardarea.lua:149)
    v
}

fn edition_from(name: &str) -> Option<CEdition> {
    match name.trim_start_matches("e_") {
        "foil" => Some(CEdition::Foil),
        "holo" => Some(CEdition::Holo),
        "polychrome" => Some(CEdition::Polychrome),
        "negative" => Some(CEdition::Negative),
        "" | "-" => None,
        e => panic!("bad edition {e}"),
    }
}

fn enh_from(name: &str) -> Enhancement {
    match name {
        "" | "-" | "c_base" => Enhancement::None,
        "m_bonus" => Enhancement::Bonus,
        "m_mult" => Enhancement::Mult,
        "m_wild" => Enhancement::Wild,
        "m_glass" => Enhancement::Glass,
        "m_steel" => Enhancement::Steel,
        "m_stone" => Enhancement::Stone,
        "m_gold" => Enhancement::Gold,
        "m_lucky" => Enhancement::Lucky,
        e => panic!("bad enhancement {e}"),
    }
}

/// Execute one token. Returns false when the token is illegal for the engine
/// (a refusal the oracle did not make shows up as an observation mismatch).
fn exec(g: &mut Game, token: &str) {
    let (verb, arg) = token.split_once(':').unwrap_or((token, ""));
    match verb {
        "joker" => {
            let (spec, flags) = match arg.find('+') {
                Some(p) => (&arg[..p], &arg[p..]),
                None => (arg, ""),
            };
            let (key, ed) = spec.split_once('@').unwrap_or((spec, ""));
            let edition = match edition_from(ed) {
                None => None,
                Some(CEdition::Foil) => Some(GEdition::Foil),
                Some(CEdition::Holo) => Some(GEdition::Holo),
                Some(CEdition::Polychrome) => Some(GEdition::Polychrome),
                Some(CEdition::Negative) => Some(GEdition::Negative),
            };
            let limit = g.joker_slots + if ed == "negative" { 1 } else { 0 };
            if g.jokers.len() as i64 >= limit {
                return;
            }
            g.debug_add_joker(key, edition);
            if flags.contains("+perished") {
                // set_perishable (only for perishable_compat centers), tally 0,
                // then set_debuff(true): the persistent expired-perishable debuff.
                let compat = balatro_engine::content::JOKERS
                    .iter()
                    .find(|c| c.key == key)
                    .map(|c| c.perishable_compat)
                    .unwrap_or(false);
                if compat {
                    let i = g.jokers.len() - 1;
                    g.jokers[i].perishable = true;
                    g.jokers[i].perish_tally = 0;
                    g.debug_set_joker_debuff(i, true);
                }
            }
        }
        "cons" => {
            if g.consumables.len() < g.consumable_slots {
                g.debug_add_consumable(arg);
            }
        }
        "dollars" => g.dollars = arg.parse().unwrap(),
        "prob" => g.prob_normal = arg.parse().unwrap(),
        "enhlow" => {
            let n: i32 = arg.parse().unwrap();
            let all = g.deck.cards.iter_mut().chain(g.hand.iter_mut()).chain(g.discard_pile.iter_mut());
            for c in all {
                if c.id <= n {
                    c.enhancement = Enhancement::Bonus;
                }
            }
        }
        "blind" => g.blind.as_mut().unwrap().chips = arg.parse().unwrap(),
        "try" => {
            let p = with_forced(g, positions(arg));
            g.play(p);
        }
        // `money:N`: an `ease_dollars` event (the oracle pumps frames, so the Luxury Tax poll runs)
        "money" => {
            g.dollars = arg.parse().unwrap();
            g.luxury_sync();
        }
        "hands" => g.hands_left = arg.parse().unwrap(),
        "discards" => g.discards_left = arg.parse().unwrap(),
        "craft" => {
            for item in arg.split(',') {
                let (i, spec) = item.split_once('=').unwrap();
                let i: usize = i.parse::<usize>().unwrap() - 1;
                let p: Vec<&str> = spec.split('/').collect();
                let b = p[0].as_bytes();
                // set_base / set_ability end in `G.GAME.blind:debuff_card(self)`.
                let smeared = g.has_joker("j_smeared");
                let pareidolia = g.has_joker("j_pareidolia");
                let boss = g.blind.as_ref().and_then(|bl| bl.boss.clone());
                let c = &mut g.hand[i];
                c.id = rank_from_letter(b[2] as char);
                c.suit = suit_from_letter(b[0] as char);
                c.enhancement = enh_from(p.get(1).copied().unwrap_or("-"));
                if let Some(e) = p.get(2).filter(|e| **e != "" && **e != "-") {
                    c.edition = edition_from(e);
                }
                if let Some(s) = p.get(3).filter(|s| **s != "" && **s != "-") {
                    c.seal = match *s {
                        "Red" => Some(Seal::Red),
                        "Blue" => Some(Seal::Blue),
                        "Gold" => Some(Seal::Gold),
                        "Purple" => Some(Seal::Purple),
                        s => panic!("bad seal {s}"),
                    };
                }
                // set_ability rebuilds `ability` (card.lua:2791+): only
                // forced_selection and perma_bonus survive, so the Pillar's
                // `played_this_ante` mark is gone.
                c.played_this_ante = false;
                // ... and `perma_debuff` (challenge Double or Nothing): a rewritten card is cured, whatever the
                // blind (`Blind:debuff_card` then clears its `debuff` or lets the boss set it again).
                if c.perma_debuff {
                    c.perma_debuff = false;
                    c.debuff = false;
                }
                if let Some(b) = &boss {
                    b.debuff_card(c, smeared, pareidolia);
                }
            }
        }
        "tags" => {
            let (a, b) = arg.split_once(',').unwrap();
            g.tag_small = a.to_string();
            g.tag_big = b.to_string();
        }
        "select" => g.select_blind(),
        "play" => {
            g.blind.as_mut().unwrap().chips = 0.0;
            let p = with_forced(g, positions(arg));
            g.play(p);
        }
        "live" => {
            g.blind.as_mut().unwrap().chips = 1e300;
            let p = with_forced(g, positions(arg));
            g.play(p);
        }
        "discard" => {
            let p = with_forced(g, positions(arg));
            g.discard(p)
        }
        "cash" => g.cash_out(),
        "endshop" => g.end_shop(),
        "reroll" => {
            g.reroll();
        }
        "skip" => g.skip_blind(),
        "buyj" | "buyc" => {
            let i: usize = arg.parse().unwrap();
            let card = g.shop.as_ref().unwrap().jokers[i].clone();
            if card.front_key.is_some() {
                g.buy_playing_card(i);
            } else {
                match center_set(&card.center_key).unwrap_or("Default") {
                    "Joker" => {
                        g.buy_joker(i);
                    }
                    _ => {
                        g.buy_consumable(i);
                    }
                }
            }
        }
        "jmove" => {
            // drag joker F (1-based) so that it lands at slot T: `Game::move_joker`, which then
            // runs the joker area's pinned sort (cardarea.lua:528)
            let (f, t) = arg.split_once('.').unwrap();
            g.move_joker(f.parse::<usize>().unwrap() - 1, t.parse::<usize>().unwrap() - 1);
        }
        "buyv" => {
            g.buy_voucher_at(arg.parse().unwrap());
        }
        "buyu" => {
            // buy and use shop card I (a consumable): buy_from_shop with id 'buy_and_use'
            g.buy_and_use_consumable(arg.parse().unwrap());
        }
        "voucher" => g.debug_redeem_voucher(arg),
        "buypack" => {
            g.buy_pack(arg.parse().unwrap());
        }
        "pick" => {
            let (i, t) = arg.split_once(':').unwrap_or((arg, ""));
            g.pack_pick(i.parse().unwrap(), positions(t));
        }
        "skippack" => g.pack_skip(),
        "sellj" => {
            g.sell_joker(arg.parse().unwrap());
        }
        "sellc" => {
            g.sell_consumable(arg.parse().unwrap());
        }
        "use" => {
            let (i, t) = arg.split_once(':').unwrap_or((arg, ""));
            g.use_consumable(i.parse().unwrap(), positions(t));
        }
        v => panic!("unknown token verb {v}"),
    }
}

struct Scenario {
    id: String,
    seed: String,
    boss: Option<String>,
    joker: String,
    program: String,
    tokens: Vec<String>,
    /// per-observation hash (compact fixture) or full text (JB_FULL)
    want: Vec<String>,
}

/// The real challenge a scenario id `x.ch_<short>_...` starts (challenge `c_<short>_1`); see
/// tools/joker_branches/challenge_custom.lua.
fn challenge_of_scenario(id: &str) -> Option<&'static balatro_engine::challenge::ChallengeDef> {
    balatro_engine::challenge::CHALLENGES.iter().find(|c| {
        let short = c.id.strip_prefix("c_").and_then(|s| s.strip_suffix("_1")).unwrap();
        id.starts_with(&format!("x.ch_{short}_"))
    })
}

fn start(sc: &Scenario) -> Game {
    if let Some(def) = challenge_of_scenario(&sc.id) {
        // `x.ch_<short>_k<stake>`: the same challenge at another stake (the real game starts challenges at
        // White only; `start_run` accepts any stake).
        let short = def.id.strip_prefix("c_").unwrap().strip_suffix("_1").unwrap();
        let rest = &sc.id[format!("x.ch_{short}_").len()..];
        let stake = rest
            .strip_prefix('k')
            .and_then(|r| r.chars().next())
            .and_then(|c| c.to_digit(10))
            .map_or(1, |s| s as u8);
        // G.FORCE_BOSS ignores the challenge's banned bosses; the oracle clears it right after
        // `D.new_run`, so it forces the FIRST boss draw only (the engine's `force_boss` would keep forcing).
        let mut g = Game::new_run_challenge_cfg(
            def,
            &sc.seed,
            sc.boss.as_deref(),
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
            stake,
        );
        g.force_boss = None;
        return g;
    }
    // Review scenarios `x.rvdk_<deck key>_<stake>` run on another deck / stake (see
    // tools/joker_branches/review_regen.sh); every other scenario is Red deck, White stake.
    if let Some(rest) = sc.id.strip_prefix("x.rvdk_").or_else(|| sc.id.strip_prefix("x.hsdk_")) {
        let (deck, stake) = rest.rsplit_once('_').expect("x.rvdk_<deck>_<stake>");
        let idx = balatro_engine::content::BACKS.iter().position(|b| b.key == deck).expect("deck key") as u8;
        return Game::new_run_deck_staked(
            &sc.seed,
            sc.boss.as_deref(),
            std::collections::HashSet::new(),
            stake.parse().unwrap(),
            idx,
        );
    }
    match &sc.boss {
        Some(b) => Game::new_run_forced_boss(&sc.seed, Some(b)),
        None => Game::new_run(&sc.seed),
    }
}

fn load_compact() -> Vec<Scenario> {
    let owned;
    let text: &str = match std::env::var("JB_FIXTURE") {
        Ok(p) => {
            owned = std::fs::read_to_string(p).expect("JB_FIXTURE file");
            &owned
        }
        Err(_) => include_str!("fixtures/joker_branch_vectors.tsv"),
    };
    let mut dict: BTreeMap<usize, String> = BTreeMap::new();
    let mut scs: BTreeMap<String, Scenario> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "T" => {
                dict.insert(f[1].parse().unwrap(), f[2].to_string());
            }
            "S" => {
                let tokens: Vec<String> = f[6].split(',').map(|n| dict[&n.parse::<usize>().unwrap()].clone()).collect();
                order.push(f[1].to_string());
                scs.insert(
                    f[1].to_string(),
                    Scenario {
                        id: f[1].to_string(),
                        seed: f[2].to_string(),
                        boss: if f[3] == "-" { None } else { Some(f[3].to_string()) },
                        joker: f[4].to_string(),
                        program: f[5].to_string(),
                        tokens,
                        want: Vec::new(),
                    },
                );
            }
            "H" => {
                scs.get_mut(f[1]).unwrap().want = f[2].split(',').map(|s| s.to_string()).collect();
            }
            r => panic!("bad row kind {r}"),
        }
    }
    order.into_iter().map(|id| scs.remove(&id).unwrap()).collect()
}

fn load_full(path: &str) -> Vec<Scenario> {
    let text = std::fs::read_to_string(path).expect("JB_FULL file");
    parse_full(&text)
}

fn parse_full(text: &str) -> Vec<Scenario> {
    let mut out: Vec<Scenario> = Vec::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "SC" => out.push(Scenario {
                id: f[1].to_string(),
                seed: f[2].to_string(),
                boss: if f[3] == "-" { None } else { Some(f[3].to_string()) },
                joker: f[4].to_string(),
                program: f[5].to_string(),
                tokens: Vec::new(),
                want: Vec::new(),
            }),
            "ST" => {
                let s = out.last_mut().unwrap();
                s.tokens.push(f[3].to_string());
                s.want.push(f[4].to_string());
            }
            _ => {}
        }
    }
    out
}

fn diff_fields(want: &str, got: &str) -> String {
    let w: Vec<&str> = want.split('|').collect();
    let g: Vec<&str> = got.split('|').collect();
    let mut out = String::new();
    for (a, b) in w.iter().zip(&g) {
        if a != b {
            out.push_str(&format!("\n      oracle {a}\n      engine {b}"));
        }
    }
    out
}

/// Replays one scenario; returns the first failure.
fn replay(sc: &Scenario, full: bool) -> Option<String> {
    let mut g = start(sc);
    for (i, token) in sc.tokens.iter().enumerate() {
        if i > 0 {
            if g.state == State::GameOver {
                return Some(format!("{} #{i} {token}: engine is in GAME_OVER but the oracle continued", sc.id));
            }
            exec(&mut g, token);
        }
        let mut obs = observe(&mut g);
        // The hand-size scenarios (handsize_scenarios_full.tsv) carry a last field `rhs=`:
        // `G.hand.config.real_card_limit`, the signed hand size behind card_limit = max(0, real).
        if full && sc.want[i].contains("|rhs=") && !sc.want[i].contains("|jr=") {
            obs.push_str(&format!("|rhs={}", g.hand_size));
        }
        // The challenge scenarios (challenge_scenarios_full.tsv) carry `challenge_extra` fields.
        if full && sc.want[i].contains("|jr=") {
            obs.push('|');
            obs.push_str(&challenge_extra(&g));
        }
        if full {
            // `p_buffoon_normal_1` / `_2` of the first shop are the same pack: the variant comes from the
            // UNSEEDED global PRNG (common_events.lua:1946, item_gen.rs module doc); every parity suite
            // compares the normalized name.
            let (want, obs) = if sc.want[i].contains("|jr=") {
                (
                    sc.want[i].replace("p_buffoon_normal_2", "p_buffoon_normal_1"),
                    obs.replace("p_buffoon_normal_2", "p_buffoon_normal_1"),
                )
            } else {
                (sc.want[i].clone(), obs)
            };
            if obs != want {
                return Some(format!("{} #{i} {token}:{}", sc.id, diff_fields(&want, &obs)));
            }
        } else if fnv32(&obs) != sc.want[i] {
            return Some(format!("{} #{i} {token}: observation hash differs (rerun with JB_FULL for the fields)\n      engine {obs}", sc.id));
        }
    }
    None
}

#[test]
fn joker_branches_match_the_oracle() {
    let only: Option<Vec<String>> = std::env::var("JB_ONLY").ok().map(|s| s.split(',').map(|x| x.to_string()).collect());
    let full_path = std::env::var("JB_FULL").ok();
    let scenarios = match &full_path {
        Some(p) => load_full(p),
        None => load_compact(),
    };
    let max_fail: usize = std::env::var("JB_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    let mut fails: Vec<String> = Vec::new();
    let mut by_joker: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut rows = 0usize;
    let mut checked = 0usize;
    for sc in &scenarios {
        if let Some(o) = &only {
            if !o.contains(&sc.joker) {
                continue;
            }
        }
        checked += 1;
        rows += sc.tokens.len();
        let e = by_joker.entry(sc.joker.clone()).or_insert((0, 0));
        e.0 += 1;
        if let Some(f) = replay(sc, full_path.is_some()) {
            e.1 += 1;
            fails.push(f);
        }
        let _ = (&sc.program, &sc.id);
    }
    eprintln!("joker-branch sweep: {} scenarios, {} observations, {} jokers, {} failing scenarios", checked, rows, by_joker.len(), fails.len());
    assert!(
        fails.is_empty(),
        "{} of {} scenarios diverge from the oracle (first {}):\n{}",
        fails.len(),
        checked,
        max_fail.min(fails.len()),
        fails.iter().take(max_fail).cloned().collect::<Vec<_>>().join("\n")
    );
    if only.is_none() && full_path.is_none() && std::env::var("JB_FIXTURE").is_err() {
        assert!(by_joker.len() >= 150, "the fixture must cover all 150 jokers (has {})", by_joker.len());
    }
}

// ---------------------------------------------------------------------------
// ADVERSARIAL REVIEW scenarios (reviewer of the integrated fidelity branch).
//
// tests/fixtures/review_scenarios_full.tsv is a `--full` oracle run of 68 extra
// hand-written scenarios (tools/joker_branches/review_custom.lua, regenerated by
// tools/joker_branches/review_regen.sh): Matador / Bull / Bootstraps with
// Blueprint / Brainstorm, Chicot, Luchador and every hand-rejecting boss, Wheel with
// two Oops! All 6s, Caino with Pareidolia / debuffed faces / glass, Mime with
// several copies, Stencil with Negative copies, and boss debuffs under mid-blind
// changes. They are NOT in the joker-branch matrix (which has one joker stack per
// boss and never changes a card's suit / rank / enhancement or sells Pareidolia /
// Smeared while a suit / face debuff boss is active).
//
// REVIEW_FIXES are the scenarios the engine FAILED when the review found them
// (Blind:debuff_card was only run at set_blind and disable, The Plant ignored
// Pareidolia, a re-added Turtle Bean restored the full +5, set_ability's reset of
// `played_this_ante` was not modelled). They now pass; `--features
// legacy_review_fixes` switches the four fixes off again and fails exactly them.
// ---------------------------------------------------------------------------
const REVIEW_FIXES: &[&str] = &[
    "x.rv_plant_pareidolia", // The Plant x Pareidolia: every card is a face (blind.lua:630 -> card.lua:967), set_blind itself
    "x.rv_club_smeared",     // selling Smeared Joker re-runs debuff_card on every card (card.lua:641 -> blind.lua:209)
    "x.rv_head_smeared",     // same, The Head
    "x.rv_club_lovers",      // set_ability re-runs debuff_card (card.lua:365): The Lovers -> Wild is debuffed by The Club
    "x.rv_plant_strength",   // set_base re-runs debuff_card (card.lua:143, :561): Strength 10 -> J is a face under The Plant
    "x.rv_window_star",      // The Star / The World change suits under a suit boss
    "x.rv_goad_sigil",       // Sigil changes every suit under The Goad
    // Crimson Heart un-debuffs a DECAYED Turtle Bean: add_to_deck re-adds `ability.extra.h_size` (the
    // remaining bonus, card.lua:606), the engine used to add the full 5.
    "x.rv_crimson_perish",
    "x.rv_bean_ankh",             // Ankh copies a decayed Turtle Bean: the copy's add_to_deck adds the remaining bonus
    "x.rv_bean_crimson_sell",     // decayed Turtle Bean debuffed / sold under Crimson Heart
    "x.rv_plant_pareidolia_add",  // Pareidolia bought / sold mid-blind under The Plant
    "x.rv_plant_stone_pareidolia", // Stone cards are faces for a Pareidolia owner
    "x.rv_pillar_tarots",         // set_ability (enhancement Tarots) drops played_this_ante, set_base (Strength) keeps it
    "x.rv_pillar_midas",          // Midas Mask's set_ability drops it
    "x.rv_pillar_vampire",        // Vampire's set_ability drops it
];

fn review_scenarios() -> Vec<Scenario> {
    parse_full(include_str!("fixtures/review_scenarios_full.tsv"))
}

#[test]
fn review_scenarios_match_the_oracle() {
    let all = review_scenarios();
    assert!(all.len() >= 63, "fixture lost scenarios: {}", all.len());
    for id in REVIEW_FIXES {
        assert!(all.iter().any(|s| s.id == *id), "review fix scenario {id} is missing from the fixture");
    }
    let mut fails = Vec::new();
    for sc in &all {
        if let Some(f) = replay(sc, true) {
            fails.push(f);
        }
    }
    eprintln!("review scenarios: {} checked, {} failing", all.len(), fails.len());
    assert!(fails.is_empty(), "{} review scenarios diverge:
{}", fails.len(), fails.join("
"));
}

// ---------------------------------------------------------------------------
// HAND SIZE AT ZERO OR BELOW (the development log 29.24).
//
// tests/fixtures/handsize_scenarios_full.tsv is a `--full` oracle run of the scenarios of
// tools/joker_branches/handsize_custom.lua (regenerated by tools/joker_branches/handsize_regen.sh):
// the hand size driven to exactly 0 and below 0 by Stuntman / Merry Andy / Ouija / Ectoplasm / the Manacle
// before the blind and in the middle of a round, back above zero by selling, Arcana / Spectral packs at a
// hand size of zero or less, a Turtle Bean running out, the Juggle tag, The Serpent. Every observation
// carries `rhs=`, the game's signed `real_card_limit` (the `hsz=` column is `card_limit = max(0, real)`).
// `--features legacy_hand_size_fix` restores the old clamp / no GAME_OVER and fails HANDSIZE_FIXES (the teeth).
// ---------------------------------------------------------------------------
const HANDSIZE_FIXES: &[&str] = &[
    "x.hs_a_neg",                // five Stuntmen: -2; the blind ends the run
    "x.hs_c_sell_zero_select",   // -2 + 2 = 0 (a clamp at 0 says 2): the blind ends the run
    "x.hs_b_ouija",              // Ouija to 0 with a card in hand: the empty hand ends the run
    "x.hs_a_zero",               // exactly 0: the blind ends the run
];

fn handsize_scenarios() -> Vec<Scenario> {
    parse_full(include_str!("fixtures/handsize_scenarios_full.tsv"))
}

#[test]
fn handsize_scenarios_match_the_oracle() {
    let all = handsize_scenarios();
    assert!(all.len() >= 30, "fixture lost scenarios: {}", all.len());
    for id in HANDSIZE_FIXES {
        assert!(all.iter().any(|s| s.id == *id), "hand-size scenario {id} is missing from the fixture");
    }
    let mut fails = Vec::new();
    for sc in &all {
        if let Some(f) = replay(sc, true) {
            fails.push(f);
        }
    }
    let rows: usize = all.iter().map(|s| s.tokens.len()).sum();
    eprintln!("hand-size scenarios: {} checked, {} observations, {} failing", all.len(), rows, fails.len());
    assert!(fails.is_empty(), "{} hand-size scenarios diverge:\n{}", fails.len(), fails.join("\n"));
}

// ---------------------------------------------------------------------------
// HAND SIZE AT ZERO OR BELOW: the ADVERSARIAL REVIEW scenarios (the development log 29.24, "Review").
//
// tests/fixtures/handsize_review_scenarios_full.tsv is a `--full` oracle run of the scenarios of
// tools/joker_branches/handsize_review_custom.lua (tools/joker_branches/handsize_review_regen.sh), written
// AFTER the fix by a second reader to break it: crossings of zero several times in one round, bosses that
// touch draws or the hand (The Hook, The Serpent, The Wheel / House / Mark / Fish / Cerulean Bell / Crimson
// Heart after a redraw), a hand emptied by Immolate or The Hanged Man at a positive and at a zero limit, a
// last hand at a negative size with and without Mr. Bones, packs bought in the shop, a joker eaten by
// Ceremonial Dagger just before the first deal, Chicot disabling The Manacle at the blind's start, Crimson
// Heart switching hand-size jokers, the Juggle tag with The Manacle, three more decks.
// ---------------------------------------------------------------------------
fn handsize_review_scenarios() -> Vec<Scenario> {
    parse_full(include_str!("fixtures/handsize_review_scenarios_full.tsv"))
}

#[test]
fn handsize_review_scenarios_match_the_oracle() {
    let all = handsize_review_scenarios();
    assert!(all.len() >= 40, "fixture lost scenarios: {}", all.len());
    let mut fails = Vec::new();
    for sc in &all {
        if let Some(f) = replay(sc, true) {
            fails.push(f);
        }
    }
    let rows: usize = all.iter().map(|s| s.tokens.len()).sum();
    eprintln!("hand-size review scenarios: {} checked, {} observations, {} failing", all.len(), rows, fails.len());
    assert!(fails.is_empty(), "{} hand-size review scenarios diverge:
{}", fails.len(), fails.join("
"));
}

// ---------------------------------------------------------------------------
// THE 20 CHALLENGES (the development log 29.26).
//
// tests/fixtures/challenge_scenarios_full.tsv is a `--full` oracle run of the scenarios of
// tools/joker_branches/challenge_custom.lua (tools/joker_branches/challenge_regen.sh): the REAL game started
// with `D.new_run(seed, {challenge = G.CHALLENGES[get_challenge_int_from_id(id)]})`, a full observation after
// every action plus the challenge fields (hand size, joker_rate, inflation, pinned flags, the deck's order and
// multiset as digests, blind choices, shop rows with cost and stickers). Ids `x.ch_<short>_s<k>` are the START
// of challenge `c_<short>_1` (two rounds: blind select, the first shop with voucher / joker / pack / reroll,
// the second blind), `x.ch_<short>_r<k>` full scripted RUNS of 12 rounds (shops, packs, rerolls, skipped blinds
// with tags, discards, consumables, boss effects).
//
// CHALLENGE_XFAIL lists the scenarios that are KNOWN to diverge because the challenge carries a custom rule
// (`rules.custom`) that `Game::new_run_challenge` parses and stores but does not act on yet (work package
// 3 of the project). Every entry names the rule that makes it diverge. A scenario of a challenge without
// a custom rule (15 Minute City, On a Knife's Edge, Medusa, Fragile, Monolith) must never be listed.
// `challenge_xfail_list_is_current` fails when a listed scenario starts to pass: remove it from the list then.
// ---------------------------------------------------------------------------
fn challenge_scenarios() -> Vec<Scenario> {
    // CHALLENGE_FIXTURE=path: replay another fixture (a filtered `challenge_regen.sh` output) instead of the committed one
    if let Ok(p) = std::env::var("CHALLENGE_FIXTURE") {
        return parse_full(&std::fs::read_to_string(p).expect("CHALLENGE_FIXTURE file"));
    }
    parse_full(include_str!("fixtures/challenge_scenarios_full.tsv"))
}

/// The names of the observation fields a replay failure message lists (`oracle name=...` lines).
fn failing_fields(msg: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in msg.lines() {
        if let Some(rest) = line.trim_start().strip_prefix("oracle ") {
            let name = rest.split('=').next().unwrap_or("").to_string();
            if !out.contains(&name) {
                out.push(name);
            }
        }
    }
    out
}

/// Scenarios of challenges whose custom rule is not acted on yet: (id, the fields that may differ at the FIRST
/// diverging observation). Everything else in that observation (the deck, the kit, the money, the slots, the
/// vouchers, the tags, the boss, the shop) must still equal the oracle, and every row before it too.
/// Package 2 (the money and shop rules: no_reward*, no_extra_hand_money, no_interest, no_shop_jokers, inflation,
/// discard_cost, all_eternal, set_eternal_ante, set_joker_slots_ante) emptied the list for nine challenges; what
/// was left for package 3, which made the last four act: the list is EMPTY now (kept, with its two tests, for the next
/// rule that is ever added before its engine side).
const CHALLENGE_XFAIL: &[(&str, &[&str])] = &[
    // empty: package 3 made the last four rules act (chips_dollar_cap, flipped_cards, debuff_played_cards,
    // minus_hand_size_per_X_dollar); every one of the 20 challenges matches the oracle in every scenario
];

#[test]
fn challenge_scenarios_match_the_oracle() {
    let all = challenge_scenarios();
    let partial = std::env::var("CHALLENGE_FIXTURE").is_ok(); // a filtered fixture: no coverage assertions
    if !partial {
        assert!(all.len() >= 100, "fixture lost scenarios: {}", all.len());
    }
    // every one of the 20 challenges has start scenarios and a run; the seven without a custom rule have four
    for def in balatro_engine::challenge::CHALLENGES.iter().filter(|_| !partial) {
        let short = def.id.strip_prefix("c_").unwrap().strip_suffix("_1").unwrap();
        assert!(
            all.iter().filter(|s| s.id.starts_with(&format!("x.ch_{short}_s"))).count() >= 3,
            "{short}: start scenarios missing"
        );
        let runs = all.iter().filter(|s| s.id.starts_with(&format!("x.ch_{short}_r"))).count();
        assert!(runs >= if def.custom.is_empty() { 4 } else { 1 }, "{short}: run scenarios missing");
    }
    let mut fails = Vec::new();
    let mut by_challenge: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut print = Vec::new();
    for sc in &all {
        let def = challenge_of_scenario(&sc.id).unwrap();
        let e = by_challenge.entry(def.id.to_string()).or_insert((0, 0, 0));
        e.0 += 1;
        let xfail = CHALLENGE_XFAIL.iter().find(|(id, _)| *id == sc.id);
        match (replay(sc, true), xfail) {
            (None, _) => {}
            (Some(f), None) => {
                if std::env::var("CHALLENGE_PRINT_XFAIL").is_ok() {
                    let mut fl = failing_fields(&f);
                    fl.sort();
                    print.push(format!(
                        "    (\"{}\", &[{}]),",
                        sc.id,
                        fl.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(", ")
                    ));
                }
                e.1 += 1;
                fails.push(f)
            }
            (Some(f), Some((id, allowed))) => {
                e.2 += 1;
                let got = failing_fields(&f);
                if !got.iter().all(|g| allowed.contains(&g.as_str())) {
                    e.1 += 1;
                    fails.push(format!("{id}: diverges in fields {got:?}, only {allowed:?} are allowed:\n{f}"));
                }
            }
        }
    }
    for l in &print {
        eprintln!("{l}");
    }
    let rows: usize = all.iter().map(|s| s.tokens.len()).sum();
    eprintln!(
        "challenge scenarios: {} checked ({} listed as expected to fail), {} observations, {} failing",
        all.len(),
        CHALLENGE_XFAIL.len(),
        rows,
        fails.len()
    );
    for (c, (n, f, x)) in &by_challenge {
        eprintln!("  {c}: {n} scenarios, {x} expected to fail (rules), {f} unexpected failures");
    }
    assert!(fails.is_empty(), "{} challenge scenarios diverge:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn challenge_xfail_list_is_current() {
    let all = challenge_scenarios();
    let mut now_match = Vec::new();
    for (id, _) in CHALLENGE_XFAIL {
        let sc = all.iter().find(|s| s.id == *id).unwrap_or_else(|| panic!("{id}: not in the fixture"));
        let def = challenge_of_scenario(id).unwrap();
        assert!(
            !def.custom.is_empty(),
            "{id}: {} has no custom rule, its scenarios must match the oracle",
            def.id
        );
        if replay(sc, true).is_none() {
            now_match.push(*id);
        }
    }
    assert!(
        now_match.is_empty(),
        "{} scenarios now match the oracle: remove them from CHALLENGE_XFAIL:\n{}",
        now_match.len(),
        now_match.join("\n")
    );
}

// ---------------------------------------------------------------------------------------------------------
// THE ADVERSARIAL REVIEW OF THE 20 CHALLENGES (the development log 29.26, "Review").
// tests/fixtures/challenge_review_scenarios.tsv holds, per action of every scenario of
// tools/joker_branches/challenge_review_custom.lua (challenge_review_regen.sh), the 8-hex FNV hash of the full
// observation + the challenge fields (`challenge_extra`, the first shop's pack name normalized), from the REAL game.
// CHALLENGE_REVIEW_FIXTURE=path replays a `FULL=path challenge_review_regen.sh` output instead (full observations: the
// failure message lists the differing fields); CHALLENGE_REVIEW_FILTER=text keeps the scenarios whose id contains it.
// ---------------------------------------------------------------------------------------------------------
fn replay_review(sc: &Scenario) -> Option<String> {
    let mut g = start(sc);
    for (i, token) in sc.tokens.iter().enumerate() {
        if i > 0 {
            if g.state == State::GameOver {
                return Some(format!("{} #{i} {token}: engine is in GAME_OVER but the oracle continued", sc.id));
            }
            exec(&mut g, token);
        }
        let mut obs = observe(&mut g);
        // (a GAME_OVER row is the short `st|dol|chips|ante|rnd` string in the oracle: no extras)
        if g.state != State::GameOver {
            obs.push('|');
            obs.push_str(&challenge_extra(&g));
            obs = obs.replace("p_buffoon_normal_2", "p_buffoon_normal_1");
            // (the review's CH_EXTRA wrapper appends the game's `won` flag: the ante-8 boss has fallen)
            obs = format!("{obs}|won={}", g.won as u8);
            if std::env::var("RV_DK").is_ok() {
                // debugging aid (the oracle side: RV_DK=1 on the regen): every playing card, sorted
                let mut all: Vec<String> =
                    g.deck.cards.iter().chain(g.hand.iter()).chain(g.discard_pile.iter()).map(ch_card_key).collect();
                all.sort();
                obs = format!("{obs}|dk={}", all.join(";"));
            }
            if std::env::var("RV_UJ").is_ok() {
                // debugging aid (the oracle side: RV_UJ=1 on the regen): G.GAME.used_jokers, jokers and consumables
                let mut t: Vec<&String> = g
                    .item_ctx
                    .used_jokers
                    .iter()
                    .filter(|k| k.starts_with("j_") || (k.starts_with("c_") && k.as_str() != "c_base"))
                    .collect();
                t.sort();
                obs = format!("{obs}|uj={}", t.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(","));
                if std::env::var("RV_TRACE").is_ok_and(|v| v == sc.id) {
                    let pk = g.pack.as_ref().map(|p| p.cards.iter().map(|c| c.card.center_key.clone()).collect::<Vec<_>>().join(","));
                    eprintln!("#{i} {token} state={:?} pack={:?} uj={}", g.state, pk, t.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(","));
                }
            }
        }
        if std::env::var("RV_ROWS").is_ok_and(|v| v == sc.id) {
            eprintln!("#{i} {token} :: {}", &obs[..obs.len().min(260)]);
        }
        let want = &sc.want[i];
        if want.contains('|') {
            let want = want.replace("p_buffoon_normal_2", "p_buffoon_normal_1");
            if obs != want {
                let d = diff_fields(&want, &obs);
                let d = if d.is_empty() {
                    format!("
      (same fields) oracle {} chars, engine {} chars; oracle tail ...{}
      engine tail ...{}", want.len(), obs.len(),
                        &want[want.len().saturating_sub(160)..], &obs[obs.len().saturating_sub(160)..])
                } else {
                    d
                };
                return Some(format!("{} #{i} {token}:{}", sc.id, d));
            }
        } else if fnv32(&obs) != *want {
            return Some(format!(
                "{} #{i} {token}: observation hash differs (regenerate FULL=path and rerun with CHALLENGE_REVIEW_FIXTURE=path)",
                sc.id
            ));
        }
    }
    None
}

fn challenge_review_scenarios() -> Vec<Scenario> {
    let mut all = match std::env::var("CHALLENGE_REVIEW_FIXTURE") {
        Ok(p) => parse_full(&std::fs::read_to_string(p).expect("CHALLENGE_REVIEW_FIXTURE file")),
        Err(_) => parse_full(include_str!("fixtures/challenge_review_scenarios.tsv")),
    };
    if let Ok(f) = std::env::var("CHALLENGE_REVIEW_FILTER") {
        all.retain(|s| s.id.contains(&f));
    }
    all
}

#[test]
fn challenge_review_scenarios_match_the_oracle() {
    let all = challenge_review_scenarios();
    let partial = std::env::var("CHALLENGE_REVIEW_FIXTURE").is_ok() || std::env::var("CHALLENGE_REVIEW_FILTER").is_ok();
    if !partial {
        assert!(all.len() >= 100, "fixture lost scenarios: {}", all.len());
        for def in balatro_engine::challenge::CHALLENGES.iter() {
            let short = def.id.strip_prefix("c_").unwrap().strip_suffix("_1").unwrap();
            for k in ["a", "b", "c"] {
                assert!(all.iter().any(|s| s.id == format!("x.ch_{short}_rv{k}")), "{short}: random run {k} missing");
            }
        }
    }
    let mut fails = Vec::new();
    let mut rows = 0usize;
    let mut by_challenge: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for sc in &all {
        let def = challenge_of_scenario(&sc.id).unwrap();
        rows += sc.tokens.len();
        let e = by_challenge.entry(def.id.to_string()).or_insert((0, 0));
        e.0 += 1;
        if let Some(f) = replay_review(sc) {
            e.1 += 1;
            fails.push(f);
        }
    }
    eprintln!("challenge review scenarios: {} checked, {} observations, {} failing", all.len(), rows, fails.len());
    for (c, (n, f)) in &by_challenge {
        eprintln!("  {c}: {n} scenarios, {f} failing");
    }
    assert!(fails.is_empty(), "{} review scenarios diverge:\n{}", fails.len(), fails.join("\n"));
}
