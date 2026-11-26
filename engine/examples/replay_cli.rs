//! replay_cli — stdin/stdout JSON-lines driver for replay-parity
//! certification against the SHIPPED game (harness/replay_cert.py).
//!
//! Protocol: one JSON object per input line, one JSON response per line.
//!   {"cmd":"new_run","seed":"TESTSEED","unlocked":["j_glass",...]}
//!   {"cmd":"select_blind"} | {"cmd":"skip_blind"}
//!   {"cmd":"play","positions":[0,1,2,3,4]} | {"cmd":"discard","positions":[5,6,7]}
//!   {"cmd":"cash_out"} | {"cmd":"end_shop"} | {"cmd":"reroll"}
//!   {"cmd":"buy_joker","index":0} | {"cmd":"buy_consumable","index":0}
//!   {"cmd":"buy_and_use_consumable","index":0} | {"cmd":"buy_playing_card","index":0}
//!   {"cmd":"sell_joker","index":0} | {"cmd":"sell_consumable","index":0}
//!   {"cmd":"buy_voucher"} | {"cmd":"buy_pack","index":0}
//!   {"cmd":"pack_pick","index":0,"targets":[..]} | {"cmd":"pack_skip"}
//!   {"cmd":"use_consumable","index":0,"targets":[..]}
//!   {"cmd":"move_joker","from":0,"to":1}
//!   {"cmd":"rearrange_jokers","order":[1,0,2]}   (full permutation,
//!       mirrors balatrobot's `rearrange` wholesale array replacement)
//!   {"cmd":"set","money":100,"chips":0,"hands":4,"discards":4}
//!       (any subset; mirrors balatrobot's debug `set` endpoint, which
//!       assigns G.GAME.dollars/chips/current_round.* directly)
//!   {"cmd":"add_joker","key":"j_joker","edition":"FOIL"?}
//!   {"cmd":"add_consumable","key":"c_pluto"}
//!       (mirror balatrobot's debug `add` endpoint: SMODS.add_card with a
//!       forced key/edition and force_stickers — no RNG draw)
//!   {"cmd":"boss_schedule","seed":"X","antes":8}  (no active run needed:
//!       the per-ante boss draw is play-independent — one get_new_boss call
//!       per ante — so the full sequence is derivable up front; used by the
//!       harness to seed-hunt boss coverage)
//!   {"cmd":"state"}  (dump only)   {"cmd":"quit"}
//!
//! Every successful command answers with a full state dump whose field
//! names/values mirror what balatrobot's `gamestate` endpoint exposes
//! (see %AppData%/Balatro/Mods/balatrobot/src/lua/utils/gamestate.lua),
//! so the Python orchestrator can diff the two sides nearly 1:1.
//!
//! `unlocked` = profile meta.jkr unlocks beyond fresh-profile defaults
//! (Game::new_run_unlocked); omit for a fresh profile.
//!
//! Watch-mode additions (harness/watch_play.py, env revision 5):
//!   new_run also takes "stake":1..8 (default 1), "deck":0..14 (index into
//!       content::BACKS, default 0 = Red) and "auto_order":true (mirror the
//!       env's `auto_order` joker-order macro: after every game action the
//!       same searches as engine-py core.rs `auto_order_after` run, and the
//!       response carries "joker_perm" = the permutation applied, `perm[k]` =
//!       slot BEFORE the hook of the joker now at slot k, or null).
//!   {"cmd":"card_order","positions":[..]}   (env `auto_card_order`: seat the
//!       best arrangement for this play; answers "hand_perm", perm[k] = old
//!       hand index of the card now at k, or null when nothing moves)
//!   {"cmd":"death_targets","targets":[dest,source]}  (env `ordered_targets`,
//!       answers "hand_perm" like card_order)
//!   {"cmd":"rearrange_hand","order":[..]}   {"cmd":"reroll_boss"}
//!   {"cmd":"buy_voucher_at","index":k}      {"cmd":"noop"} (an env step that
//!       changes no game state, e.g. `reach`: only the auto_order hook runs)
//! The dump also carries stake, used vouchers, every shop voucher, joker
//! stickers / debuff, and shop / pack sticker flags; blind scores use the
//! stake's score table (`G.GAME.modifiers.scaling`).

use balatro_engine::card::{Card, Edition as CardEdition, Enhancement, Seal};
use balatro_engine::content;
use balatro_engine::deck::{rank_letter, suit_letter};
use balatro_engine::game::{get_blind_amount, BlindState, Game, State};
use balatro_engine::hand_eval::HAND_TYPES;
use std::io::{BufRead, Write};

// ---------------------------------------------------------------------------
// Tiny JSON input scanners (the orchestrator emits flat, escape-free JSON).
// ---------------------------------------------------------------------------

fn get_str<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let start = line.find(&pat)? + pat.len();
    let rest = line[start..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn get_usize(line: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\":");
    let start = line.find(&pat)? + pat.len();
    let rest = line[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn get_arr_raw<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let start = line.find(&pat)? + pat.len();
    let rest = line[start..].trim_start().strip_prefix('[')?;
    let end = rest.find(']')?;
    Some(&rest[..end])
}

fn get_arr_usize(line: &str, key: &str) -> Option<Vec<usize>> {
    let raw = get_arr_raw(line, key)?;
    if raw.trim().is_empty() {
        return Some(Vec::new());
    }
    raw.split(',').map(|p| p.trim().parse().ok()).collect()
}

fn get_bool(line: &str, key: &str) -> bool {
    let pat = format!("\"{key}\":");
    match line.find(&pat) {
        Some(i) => line[i + pat.len()..].trim_start().starts_with("true"),
        None => false,
    }
}

fn get_arr_str(line: &str, key: &str) -> Option<Vec<String>> {
    let raw = get_arr_raw(line, key)?;
    if raw.trim().is_empty() {
        return Some(Vec::new());
    }
    Some(
        raw.split(',')
            .map(|p| p.trim().trim_matches('"').to_string())
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// JSON emission helpers
// ---------------------------------------------------------------------------

fn jstr(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn jnum(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn jopt(s: Option<String>) -> String {
    s.map(|x| jstr(&x)).unwrap_or_else(|| "null".into())
}

// ---------------------------------------------------------------------------
// Field mappers (balatrobot vocabulary)
// ---------------------------------------------------------------------------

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
            _ => "PACK_OPEN".into(),
        },
    }
}

fn front_key(c: &Card) -> String {
    format!("{}_{}", suit_letter(c.suit), rank_letter(c.id))
}

/// balatrobot modifier.enhancement: upper(ability.effect minus " Card").
fn enh_name(e: Enhancement) -> Option<String> {
    Some(
        match e {
            Enhancement::None => return None,
            Enhancement::Bonus => "BONUS",
            Enhancement::Mult => "MULT",
            Enhancement::Wild => "WILD",
            Enhancement::Glass => "GLASS",
            Enhancement::Steel => "STEEL",
            Enhancement::Stone => "STONE",
            Enhancement::Gold => "GOLD",
            Enhancement::Lucky => "LUCKY",
        }
        .into(),
    )
}

fn card_ed_name(e: Option<CardEdition>) -> Option<String> {
    e.map(|e| {
        match e {
            CardEdition::Foil => "FOIL",
            CardEdition::Holo => "HOLO",
            CardEdition::Polychrome => "POLYCHROME",
            CardEdition::Negative => "NEGATIVE",
        }
        .into()
    })
}

fn gen_ed_name(e: Option<balatro_engine::item_gen::Edition>) -> Option<String> {
    use balatro_engine::item_gen::Edition as E;
    e.map(|e| {
        match e {
            E::Foil => "FOIL",
            E::Holo => "HOLO",
            E::Polychrome => "POLYCHROME",
            E::Negative => "NEGATIVE",
        }
        .into()
    })
}

fn seal_name(s: Option<Seal>) -> Option<String> {
    s.map(|s| {
        match s {
            Seal::Gold => "GOLD",
            Seal::Red => "RED",
            Seal::Blue => "BLUE",
            Seal::Purple => "PURPLE",
        }
        .into()
    })
}

fn blind_status(s: BlindState) -> &'static str {
    match s {
        BlindState::Select => "SELECT",
        BlindState::Upcoming => "UPCOMING",
        BlindState::Current => "CURRENT",
        BlindState::Defeated => "DEFEATED",
        BlindState::Skipped => "SKIPPED",
        BlindState::Hide => "HIDE",
    }
}

fn blind_proto(key: &str) -> Option<&'static content::BlindProto> {
    content::BLINDS.iter().find(|b| b.key == key)
}

// ---------------------------------------------------------------------------
// State dump
// ---------------------------------------------------------------------------

fn hand_card_json(c: &Card) -> String {
    format!(
        "{{\"key\":{},\"enhancement\":{},\"edition\":{},\"seal\":{},\"debuff\":{},\"hidden\":{}}}",
        jstr(&front_key(c)),
        jopt(enh_name(c.enhancement)),
        jopt(card_ed_name(c.edition)),
        jopt(seal_name(c.seal)),
        c.debuff,
        c.face_down,
    )
}

/// balatrobot modifier.enhancement for a generated playing card
/// (`m_*` center → upper name; `c_base` → none).
fn enh_from_center(gc: &balatro_engine::item_gen::GenCard) -> Option<String> {
    if gc.front_key.is_none() {
        return None;
    }
    match gc.center_key.as_str() {
        "c_base" => None,
        "m_bonus" => Some("BONUS".to_string()),
        "m_mult" => Some("MULT".to_string()),
        "m_wild" => Some("WILD".to_string()),
        "m_glass" => Some("GLASS".to_string()),
        "m_steel" => Some("STEEL".to_string()),
        "m_stone" => Some("STONE".to_string()),
        "m_gold" => Some("GOLD".to_string()),
        "m_lucky" => Some("LUCKY".to_string()),
        other => Some(format!("UNKNOWN:{other}")),
    }
}

/// Shop/pack GenCard: `key` mirrors balatrobot (`card_key` for playing
/// cards, else center key); enhancement is derived from the enhancement
/// center for playing cards.
fn gen_card_json(gc: &balatro_engine::item_gen::GenCard) -> String {
    let key = gc.front_key.clone().unwrap_or_else(|| gc.center_key.clone());
    let enh = enh_from_center(gc);
    format!(
        "{{\"key\":{},\"center\":{},\"enhancement\":{},\"edition\":{},\"cost\":{},\
         \"eternal\":{},\"perishable\":{},\"rental\":{}}}",
        jstr(&key),
        jstr(&gc.center_key),
        jopt(enh),
        jopt(gen_ed_name(gc.edition)),
        gc.cost,
        gc.eternal,
        gc.perishable,
        gc.rental,
    )
}

// ---------------------------------------------------------------------------
// auto_order mirror (engine-py/src/core.rs `auto_order_after`, revision 5)
// ---------------------------------------------------------------------------

/// The env's exhaustive limit for the joker-order searches (core.rs
/// `AUTO_ORDER_EXHAUSTIVE`).
const AUTO_ORDER_EXHAUSTIVE: usize = 120;

fn card_edition_id(e: Option<CardEdition>) -> u64 {
    match e {
        None => 0,
        Some(CardEdition::Foil) => 1,
        Some(CardEdition::Holo) => 2,
        Some(CardEdition::Polychrome) => 3,
        Some(CardEdition::Negative) => 4,
    }
}

/// core.rs `joker_order_fp` (verbatim).
fn joker_order_fp(g: &Game) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for j in &g.jokers {
        h = (h ^ j.sort_id).wrapping_mul(0x0000_0100_0000_01B3);
        h = (h ^ j.kind.key().len() as u64 ^ (card_edition_id(j.edition) << 8))
            .wrapping_mul(0x0000_0100_0000_01B3);
    }
    h | 1
}

/// core.rs `joker_set_sig` (verbatim).
fn joker_set_sig(g: &Game) -> u64 {
    let mut h = (g.jokers.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for j in &g.jokers {
        let mut x = j.sort_id ^ (card_edition_id(j.edition) << 48);
        for b in j.kind.key().bytes() {
            x = (x ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        x ^= x >> 29;
        h = h.wrapping_add(x.wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1);
    }
    h | 1
}

#[derive(Default)]
struct AutoOrder {
    on: bool,
    sig: u64,
    fp: u64,
    ante: i32,
}

/// Compose a joker re-seat `order` (order[k] = current slot of the joker that
/// ends at k) into `cur` (cur[k] = slot before the hook of the joker at k).
fn compose(cur: &mut Vec<usize>, order: &[usize]) {
    let old = cur.clone();
    for (k, &o) in order.iter().enumerate() {
        cur[k] = old[o];
    }
}

/// core.rs `auto_order_after` for one env step; returns the overall
/// permutation applied (None when the slots did not move).
fn auto_order_after(g: &mut Game, st: &mut AutoOrder, was_move_joker: bool) -> Option<Vec<usize>> {
    if !st.on {
        return None;
    }
    if g.state == State::GameOver || g.jokers.len() < 2 {
        st.sig = 0;
        st.fp = 0;
        return None;
    }
    let mut cur: Vec<usize> = (0..g.jokers.len()).collect();
    let mut moved = false;
    let sig = joker_set_sig(g);
    if was_move_joker {
        st.sig = sig;
        st.fp = joker_order_fp(g);
    } else if sig != st.sig || joker_order_fp(g) != st.fp || g.ante != st.ante {
        st.ante = g.ante;
        if let Some(c) = g.best_joker_order_macro_with(AUTO_ORDER_EXHAUSTIVE) {
            if c.changed && g.apply_joker_order(&c.order) {
                compose(&mut cur, &c.order);
                moved = true;
            }
        }
        st.sig = sig;
        st.fp = joker_order_fp(g);
    }
    if g.state == State::SelectingHand && g.joker_order_hand_dependent() {
        if let Some(c) = g.best_joker_order_for_hand_with(AUTO_ORDER_EXHAUSTIVE) {
            if c.changed && g.apply_joker_order(&c.order) {
                compose(&mut cur, &c.order);
                moved = true;
                st.fp = joker_order_fp(g);
            }
        }
    }
    if moved && cur.iter().enumerate().any(|(k, &p)| k != p) {
        Some(cur)
    } else {
        None
    }
}

fn perm_json(p: &Option<Vec<usize>>) -> String {
    match p {
        None => "null".into(),
        Some(v) => format!(
            "[{}]",
            v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
        ),
    }
}

/// Attach extra fields to a dump (which ends with '}').
fn with_extra(dump: String, extra: &str) -> String {
    if extra.is_empty() {
        return dump;
    }
    let mut d = dump;
    d.pop();
    format!("{d},{extra}}}")
}

fn dump(g: &mut Game) -> String {
    g.refresh_swashbuckler();

    let hand: Vec<String> = g.hand.iter().map(hand_card_json).collect();
    let deck: Vec<String> = g.deck.cards.iter().map(|c| jstr(&front_key(c))).collect();

    let jokers: Vec<String> = (0..g.jokers.len())
        .map(|i| {
            let key = g
                .joker_meta
                .get(i)
                .map(|m| m.key.clone())
                .unwrap_or_else(|| g.jokers[i].kind.key().to_string());
            let ed = match g.joker_meta.get(i).and_then(|m| m.edition) {
                Some(e) => gen_ed_name(Some(e)),
                None => card_ed_name(g.jokers[i].edition),
            };
            let j = &g.jokers[i];
            // balatrobot modifier.perishable = ability.perish_tally when > 0
            let perish = if j.perishable && j.perish_tally > 0 {
                j.perish_tally.to_string()
            } else {
                "null".into()
            };
            format!(
                "{{\"key\":{},\"edition\":{},\"sell\":{},\"eternal\":{},\"perishable\":{},\
                 \"rental\":{},\"debuff\":{}}}",
                jstr(&key),
                jopt(ed),
                jnum(g.joker_sell_value(i)),
                j.eternal,
                perish,
                j.rental,
                j.debuff,
            )
        })
        .collect();

    let consumables: Vec<String> = (0..g.consumables.len())
        .map(|i| {
            format!(
                "{{\"key\":{},\"sell\":{}}}",
                jstr(&g.consumables[i].key),
                jnum(g.consumable_sell_value(i)),
            )
        })
        .collect();

    // blinds dict, mirroring the mod's math:
    // score = floor(get_blind_amount(ante) * blind.mult * ante_scaling).
    // balatrobot: floor(get_blind_amount(ante) * mult * starting_params.ante_scaling),
    // get_blind_amount reading G.GAME.modifiers.scaling (the stake's table).
    let base = get_blind_amount(g.ante, g.scaling) * g.ante_scaling as f64;
    let boss_proto = blind_proto(&g.boss);
    let mut blinds = Vec::new();
    for (i, (label, key)) in [
        ("small", "bl_small".to_string()),
        ("big", "bl_big".to_string()),
        ("boss", g.boss.clone()),
    ]
    .into_iter()
    .enumerate()
    {
        let (name, mult) = match blind_proto(&key) {
            Some(p) => (p.name, p.mult),
            None => ("?", if i == 2 { 2.0 } else { 1.0 }),
        };
        // Skip-tag display name for Small/Big (balatrobot blinds.*.tag_name,
        // from G.GAME.round_resets.blind_tags; the boss row has none).
        let tag = match i {
            0 => Some(g.tag_small.as_str()),
            1 => Some(g.tag_big.as_str()),
            _ => None,
        }
        .map(|tk| {
            content::TAGS
                .iter()
                .find(|t| t.key == tk)
                .map(|t| t.name.to_string())
                .unwrap_or_else(|| format!("UNKNOWN:{tk}"))
        });
        blinds.push(format!(
            "{}:{{\"name\":{},\"score\":{},\"status\":{},\"tag\":{}}}",
            jstr(label),
            jstr(name),
            (base * mult * 1.0).floor() as i64,
            jstr(blind_status(g.blind_states[i])),
            jopt(tag),
        ));
    }
    let _ = boss_proto;

    // Current blind (engine-side truth incl. boss chip modifiers).
    let cur_blind = g.blind.as_ref().map(|b| {
        let name = blind_proto(&b.key).map(|p| p.name).unwrap_or("?");
        format!(
            "{{\"key\":{},\"name\":{},\"chips\":{}}}",
            jstr(&b.key),
            jstr(name),
            jnum(b.chips),
        )
    });

    let shop = g.shop.as_ref().map(|s| {
        let cards: Vec<String> = s.jokers.iter().map(gen_card_json).collect();
        let packs: Vec<String> = s.boosters.iter().map(gen_card_json).collect();
        let voucher = s.voucher.as_ref().map(|v| gen_card_json(v));
        let vouchers: Vec<String> = s
            .voucher
            .iter()
            .chain(s.extra_vouchers.iter())
            .map(gen_card_json)
            .collect();
        format!(
            "{{\"cards\":[{}],\"voucher\":{},\"vouchers\":[{}],\"packs\":[{}]}}",
            cards.join(","),
            voucher.unwrap_or_else(|| "null".into()),
            vouchers.join(","),
            packs.join(","),
        )
    });

    let pack = g.pack.as_ref().map(|p| {
        let cards: Vec<String> = p
            .cards
            .iter()
            .map(|it| {
                format!(
                    "{{\"key\":{},\"center\":{},\"enhancement\":{},\"edition\":{},\"seal\":{},\
                     \"eternal\":{},\"perishable\":{},\"rental\":{}}}",
                    jstr(
                        it.card
                            .front_key
                            .as_deref()
                            .unwrap_or(&it.card.center_key)
                    ),
                    jstr(&it.card.center_key),
                    jopt(enh_from_center(&it.card)),
                    jopt(gen_ed_name(it.card.edition)),
                    jopt(seal_name(it.seal)),
                    it.card.eternal,
                    it.card.perishable,
                    it.card.rental,
                )
            })
            .collect();
        format!(
            "{{\"key\":{},\"kind\":{},\"choices_left\":{},\"cards\":[{}]}}",
            jstr(&p.key),
            jstr(p.kind),
            p.choices_left,
            cards.join(","),
        )
    });

    let levels: Vec<String> = HAND_TYPES
        .iter()
        .map(|&h| {
            let l = g.levels.get(h);
            format!(
                "{}:{{\"level\":{},\"chips\":{},\"mult\":{},\"played\":{}}}",
                jstr(h.name()),
                l.level,
                jnum(l.chips),
                jnum(l.mult),
                l.played,
            )
        })
        .collect();

    let mut used_v: Vec<&String> = g.item_ctx.used_vouchers.iter().collect();
    used_v.sort();
    let used_v: Vec<String> = used_v.iter().map(|k| jstr(k)).collect();
    format!(
        "{{\"ok\":true,\"stake\":{},\"hand_size\":{},\"used_vouchers\":[{}],\
         \"state\":{},\"dollars\":{},\"chips\":{},\"hands_left\":{},\
         \"discards_left\":{},\"hands_played\":{},\"discards_used\":{},\"ante\":{},\
         \"round\":{},\"won\":{},\"reroll_cost\":{},\"deck_count\":{},\
         \"joker_count\":{},\"joker_slots\":{},\"consumable_slots\":{},\
         \"hand\":[{}],\"deck\":[{}],\"jokers\":[{}],\"consumables\":[{}],\
         \"blinds\":{{{}}},\"blind\":{},\"shop\":{},\"pack\":{},\"hand_levels\":{{{}}}}}",
        g.stake,
        g.hand_size,
        used_v.join(","),
        jstr(&state_name(g)),
        jnum(g.dollars),
        jnum(g.chips),
        g.hands_left,
        g.discards_left,
        g.hands_played_this_round,
        g.discards_used,
        g.ante,
        g.round,
        g.won,
        jnum(g.reroll_cost),
        g.deck.cards.len(),
        g.jokers.len(),
        g.joker_slots,
        g.consumable_slots,
        hand.join(","),
        deck.join(","),
        jokers.join(","),
        consumables.join(","),
        blinds.join(","),
        cur_blind.unwrap_or_else(|| "null".into()),
        shop.unwrap_or_else(|| "null".into()),
        pack.unwrap_or_else(|| "null".into()),
        levels.join(","),
    )
}

fn err(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":{}}}", jstr(msg))
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

fn main() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut game: Option<Game> = None;
    let mut ao = AutoOrder::default();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let Some(cmd) = get_str(&line, "cmd") else {
            let _ = writeln!(out, "{}", err("missing cmd"));
            let _ = out.flush();
            continue;
        };

        if cmd == "quit" {
            let _ = writeln!(out, "{{\"ok\":true,\"bye\":true}}");
            let _ = out.flush();
            break;
        }

        let resp = if cmd == "new_run" {
            match get_str(&line, "seed") {
                Some(seed) => {
                    let unlocked: std::collections::HashSet<String> =
                        get_arr_str(&line, "unlocked").unwrap_or_default().into_iter().collect();
                    // Profile discoveries (meta.jkr `discovered`): gate the
                    // Tag pool's `requires` entries.
                    let discovered: std::collections::HashSet<String> =
                        get_arr_str(&line, "discovered").unwrap_or_default().into_iter().collect();
                    let stake = get_usize(&line, "stake").unwrap_or(1).clamp(1, 8) as u8;
                    // "deck_key":"b_red" (a key of content::BACKS) or "deck":index
                    let deck = match get_str(&line, "deck_key") {
                        Some(k) => content::BACKS.iter().position(|b| b.key == k).unwrap_or(0),
                        None => get_usize(&line, "deck").unwrap_or(0),
                    }
                    .min(14) as u8;
                    game = Some(Game::new_run_profile_deck(
                        seed, None, unlocked, discovered, stake, deck, None,
                    ));
                    ao = AutoOrder {
                        on: get_bool(&line, "auto_order"),
                        ..Default::default()
                    };
                    dump(game.as_mut().unwrap())
                }
                None => err("new_run: missing seed"),
            }
        } else if cmd == "boss_schedule" {
            // Per-ante boss keys for a seed WITHOUT playing: the shipped
            // game draws exactly one boss per ante (start_run +
            // reset_blinds after each boss defeat), each draw a pure
            // function of the seed, the ante, and bosses_used — never of
            // play actions. Used by the harness for boss-coverage
            // seed-hunting. Does not touch the active run.
            match get_str(&line, "seed") {
                Some(seed) => {
                    let antes = get_usize(&line, "antes").unwrap_or(8).clamp(1, 12);
                    let mut g = Game::new_run(seed);
                    let mut bosses: Vec<String> = vec![jstr(&g.boss)];
                    for _ in 1..antes {
                        g.ante += 1;
                        g.item_ctx.ante = g.ante as i64;
                        let b = balatro_engine::item_gen::get_new_boss(
                            &mut g.rng,
                            &mut g.item_ctx,
                        );
                        bosses.push(jstr(b));
                    }
                    format!("{{\"ok\":true,\"bosses\":[{}]}}", bosses.join(","))
                }
                None => err("boss_schedule: missing seed"),
            }
        } else {
            match game.as_mut() {
                None => err("no active run"),
                Some(g) => {
                    let positions = || get_arr_usize(&line, "positions").unwrap_or_default();
                    let targets = || get_arr_usize(&line, "targets").unwrap_or_default();
                    let index = get_usize(&line, "index");
                    let mut extra = String::new();
                    // Commands that are an env step of their own run the
                    // auto_order hook afterwards (core.rs step_masked).
                    let is_step = !matches!(
                        cmd,
                        "state" | "set" | "add_joker" | "add_consumable" | "rearrange_hand"
                            | "rearrange_jokers" | "card_order" | "death_targets"
                    );
                    let r: Result<(), String> = match cmd {
                        "state" => Ok(()),
                        "noop" => Ok(()),
                        "card_order" => {
                            let p = positions();
                            if g.state != State::SelectingHand {
                                Err("card_order: not in SELECTING_HAND".into())
                            } else {
                                let mut perm: Option<Vec<usize>> = None;
                                if let Some(b) = g.best_card_order(&p) {
                                    if b.changed {
                                        if let Some(pm) = g.card_order_permutation(&p, &b.order) {
                                            if g.apply_card_order(&p, &b.order)
                                                && pm.iter().enumerate().any(|(k, &x)| k != x)
                                            {
                                                perm = Some(pm);
                                            }
                                        }
                                    }
                                }
                                extra = format!("\"hand_perm\":{}", perm_json(&perm));
                                Ok(())
                            }
                        }
                        "death_targets" => {
                            let t = targets();
                            let n = g.hand.len();
                            let mut perm: Option<Vec<usize>> = None;
                            if let [dest, source] = t[..] {
                                if source < dest && dest < n && g.arrange_death_targets(dest, source) {
                                    let mut pm: Vec<usize> = (0..n).collect();
                                    pm.swap(dest, source);
                                    perm = Some(pm);
                                }
                            }
                            extra = format!("\"hand_perm\":{}", perm_json(&perm));
                            Ok(())
                        }
                        "rearrange_hand" => match get_arr_usize(&line, "order") {
                            Some(o) if g.rearrange_hand(&o) => Ok(()),
                            _ => Err("rearrange_hand: refused".into()),
                        },
                        "reroll_boss" => {
                            if g.reroll_boss() {
                                Ok(())
                            } else {
                                Err("reroll_boss: refused".into())
                            }
                        }
                        "buy_voucher_at" => match index {
                            None => Err("buy_voucher_at: missing index".into()),
                            Some(i) => {
                                if g.state == State::Shop && g.buy_voucher_at(i) {
                                    Ok(())
                                } else {
                                    Err(format!("buy_voucher_at({i}): refused"))
                                }
                            }
                        },
                        "select_blind" => {
                            if g.state == State::BlindSelect {
                                g.select_blind();
                                Ok(())
                            } else {
                                Err("select_blind: not in BLIND_SELECT".into())
                            }
                        }
                        "skip_blind" => {
                            if g.state == State::BlindSelect {
                                g.skip_blind();
                                Ok(())
                            } else {
                                Err("skip_blind: not in BLIND_SELECT".into())
                            }
                        }
                        "play" => {
                            let p = positions();
                            if g.state != State::SelectingHand {
                                Err("play: not in SELECTING_HAND".into())
                            } else if p.is_empty() || p.len() > 5 || p.iter().any(|&i| i >= g.hand.len()) {
                                // (a boss-debuffed play -- The Eye repeat, The Psychic < 5 --
                                // is LEGAL in the game: it is played and scores 0; the old
                                // `is_play_legal` guard of the July cert policy refused it)
                                Err(format!("play: illegal positions {p:?}"))
                            } else {
                                g.play(p);
                                Ok(())
                            }
                        }
                        "discard" => {
                            let p = positions();
                            if g.state != State::SelectingHand {
                                Err("discard: not in SELECTING_HAND".into())
                            } else if g.discards_left == 0 || p.is_empty() {
                                Err("discard: refused".into())
                            } else {
                                g.discard(p);
                                Ok(())
                            }
                        }
                        "cash_out" => {
                            if g.state == State::RoundEval {
                                g.cash_out();
                                Ok(())
                            } else {
                                Err("cash_out: not in ROUND_EVAL".into())
                            }
                        }
                        "end_shop" => {
                            if g.state == State::Shop {
                                g.end_shop();
                                Ok(())
                            } else {
                                Err("end_shop: not in SHOP".into())
                            }
                        }
                        "reroll" => {
                            if g.state != State::Shop {
                                Err("reroll: not in SHOP".into())
                            } else if g.reroll() {
                                Ok(())
                            } else {
                                Err("reroll: refused".into())
                            }
                        }
                        "buy_joker" | "buy_consumable" | "buy_and_use_consumable"
                        | "buy_playing_card" | "sell_joker" | "sell_consumable" | "buy_pack" => {
                            match index {
                                None => Err(format!("{cmd}: missing index")),
                                Some(i) => {
                                    let ok = match cmd {
                                        "buy_joker" => g.buy_joker(i),
                                        "buy_consumable" => g.buy_consumable(i),
                                        "buy_and_use_consumable" => g.buy_and_use_consumable(i),
                                        "buy_playing_card" => g.buy_playing_card(i),
                                        "sell_joker" => g.sell_joker(i),
                                        "sell_consumable" => g.sell_consumable(i),
                                        "buy_pack" => g.buy_pack(i),
                                        _ => unreachable!(),
                                    };
                                    if ok {
                                        Ok(())
                                    } else {
                                        Err(format!("{cmd}({i}): refused"))
                                    }
                                }
                            }
                        }
                        "buy_voucher" => {
                            if g.buy_voucher() {
                                Ok(())
                            } else {
                                Err("buy_voucher: refused".into())
                            }
                        }
                        "pack_pick" => match index {
                            None => Err("pack_pick: missing index".into()),
                            Some(i) => {
                                if g.pack_pick(i, targets()) {
                                    Ok(())
                                } else {
                                    Err(format!("pack_pick({i}): refused"))
                                }
                            }
                        },
                        "pack_skip" => {
                            if g.state == State::PackOpen {
                                g.pack_skip();
                                Ok(())
                            } else {
                                Err("pack_skip: no open pack".into())
                            }
                        }
                        "use_consumable" => match index {
                            None => Err("use_consumable: missing index".into()),
                            Some(i) => {
                                if g.use_consumable(i, targets()) {
                                    Ok(())
                                } else {
                                    Err(format!("use_consumable({i}): refused"))
                                }
                            }
                        },
                        "move_joker" => {
                            match (get_usize(&line, "from"), get_usize(&line, "to")) {
                                (Some(f), Some(t)) => {
                                    if g.move_joker(f, t) {
                                        Ok(())
                                    } else {
                                        Err(format!("move_joker({f},{t}): refused"))
                                    }
                                }
                                _ => Err("move_joker: missing from/to".into()),
                            }
                        }
                        "rearrange_jokers" => {
                            // Mirrors balatrobot's `rearrange {jokers = perm}`:
                            // wholesale replacement of G.jokers.cards by a
                            // permutation of 0-based indices.
                            match get_arr_usize(&line, "order") {
                                None => Err("rearrange_jokers: missing order".into()),
                                Some(order) => {
                                    let n = g.jokers.len();
                                    let mut seen = vec![false; n];
                                    let valid = order.len() == n
                                        && order.iter().all(|&i| {
                                            i < n && !std::mem::replace(&mut seen[i], true)
                                        });
                                    if !valid {
                                        Err(format!(
                                            "rearrange_jokers: invalid permutation {order:?}"
                                        ))
                                    } else {
                                        g.jokers = order
                                            .iter()
                                            .map(|&i| g.jokers[i].clone())
                                            .collect();
                                        g.joker_meta = order
                                            .iter()
                                            .map(|&i| g.joker_meta[i].clone())
                                            .collect();
                                        Ok(())
                                    }
                                }
                            }
                        }
                        "set" => {
                            // Debug parity with balatrobot's `set` endpoint:
                            // direct assignment, no side effects
                            // (endpoints/set.lua writes G.GAME.dollars /
                            // G.GAME.chips / current_round.hands_left /
                            // current_round.discards_left verbatim).
                            if let Some(m) = get_usize(&line, "money") {
                                g.dollars = m as f64;
                            }
                            if let Some(c) = get_usize(&line, "chips") {
                                g.chips = c as f64;
                            }
                            if let Some(h) = get_usize(&line, "hands") {
                                g.hands_left = h as u32;
                            }
                            if let Some(d) = get_usize(&line, "discards") {
                                g.discards_left = d as u32;
                            }
                            Ok(())
                        }
                        "add_joker" => match get_str(&line, "key") {
                            None => Err("add_joker: missing key".into()),
                            Some(key) => {
                                use balatro_engine::item_gen::Edition as E;
                                let ed = match get_str(&line, "edition") {
                                    Some("FOIL") => Some(E::Foil),
                                    Some("HOLO") => Some(E::Holo),
                                    Some("POLYCHROME") => Some(E::Polychrome),
                                    Some("NEGATIVE") => Some(E::Negative),
                                    _ => None,
                                };
                                let key = key.to_string();
                                g.debug_add_joker(&key, ed);
                                Ok(())
                            }
                        },
                        "add_consumable" => match get_str(&line, "key") {
                            None => Err("add_consumable: missing key".into()),
                            Some(key) => {
                                let key = key.to_string();
                                g.debug_add_consumable(&key);
                                Ok(())
                            }
                        },
                        other => Err(format!("unknown cmd {other}")),
                    };
                    match r {
                        Ok(()) => {
                            if is_step {
                                let jp = auto_order_after(g, &mut ao, cmd == "move_joker");
                                extra = format!("\"joker_perm\":{}", perm_json(&jp));
                            }
                            with_extra(dump(g), &extra)
                        }
                        Err(e) => err(&e),
                    }
                }
            }
        };
        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
}
