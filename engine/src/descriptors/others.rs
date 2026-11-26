//! Descriptors for everything that is not a joker: consumables (tarot /
//! planet / spectral), vouchers, booster packs, card enhancements, blinds and
//! tags. Lighter than the joker table, same recipe: a probe on a real `Game`
//! where the engine can run the item, `content.rs` prototype fields, and
//! hand-reviewed flags (with Lua cites) for what a probe cannot see.
//!
//! Tables are separate (one per class, no shared columns):
//! `consumable_table` (52), `voucher_table` (32), `booster_table` (32),
//! `enhancement_table` (8), `blind_table` (30), `tag_table` (24).

use super::jflow::{add_jokers, boss_game, c, en, hand_with, plain_game, to_shop};
use super::jprobe::base_globals;
use super::{assemble, enc, enc_chips, enc_count, enc_dollars, enc_gain, enc_mult, DescTable, Rec};
use crate::card::{Card, Enhancement, Seal, Suit};
use crate::consumables::{highlight_limits, planet_hand};
use crate::content::{self, CenterProto};
use crate::game::{Game, State};
use crate::hand_eval::{HandType, HAND_TYPES};
use crate::item_gen::{card_cost, center_cost, GenCard, BOOSTERS};
use crate::rng::BalatroRng;

const S3: f64 = 3.0;

fn sg(x: f64) -> f64 {
    enc(x, S3)
}

/// Number following `"key":` in a config_json string.
pub fn cfg_num(json: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let i = json.find(&pat)?;
    let rest = &json[i + pat.len()..];
    let end = rest
        .find(|ch: char| !(ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e'))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// String following `"key":"` in a config_json string.
pub fn cfg_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let i = json.find(&pat)?;
    let rest = &json[i + pat.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

// ---------------------------------------------------------------------------
// Consumables.
// ---------------------------------------------------------------------------

#[derive(Default, Clone, PartialEq, Debug)]
pub struct Obs {
    pub used: bool,
    pub destroyed: f64,
    pub created_hand: f64,
    pub enh_to: [f64; 8],
    pub suit_to: [f64; 4],
    pub rank_changed: f64,
    pub rank_up: f64,
    pub seal_to: [f64; 4],
    pub ed_added: f64,
    pub money: f64,
    pub hand_size: f64,
    pub j_created: f64,
    pub j_destroyed: f64,
    pub j_edition: f64,
    pub cons_created: f64,
    pub lv_chips: f64,
    pub lv_mult: f64,
    pub lv_hands: [f64; 12],
    pub created_face: f64,
    pub created_ace: f64,
    pub created_enh: f64,
    /// Hash of the full resulting state (identities, not just counts): two
    /// seeds disagree iff the outcome involves a random pick.
    pub fp: u64,
}

const ENH_ORDER: [Enhancement; 8] = [
    Enhancement::Bonus,
    Enhancement::Mult,
    Enhancement::Wild,
    Enhancement::Glass,
    Enhancement::Steel,
    Enhancement::Stone,
    Enhancement::Gold,
    Enhancement::Lucky,
];
const SUIT_ORDER: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
const SEAL_ORDER: [Seal; 4] = [Seal::Gold, Seal::Red, Seal::Blue, Seal::Purple];

fn consumable_game(seed: &str, prob: f64) -> Game {
    let mut g = Game::new_run(seed);
    g.prob_normal = prob;
    g.dollars = 10.0;
    g.select_blind();
    add_jokers(&mut g, None);
    // Five jokers (random picks among them are unlikely to coincide across
    // seeds) and room for one more (Judgement / Wraith / The Soul).
    for _ in 0..3 {
        g.debug_add_joker("j_joker", None);
    }
    g.joker_slots = 7;
    g.hand = hand_with(vec![c(5, Suit::Spades), c(9, Suit::Hearts), c(7, Suit::Clubs)]);
    g.last_tarot_planet = Some("c_empress".to_string());
    g
}

/// Use `key` once on a fixed hand and diff everything it changed.
pub fn consumable_obs(key: &str, seed: &str, prob: f64) -> Obs {
    let mut g = consumable_game(seed, prob);
    g.debug_add_consumable(key);
    let i = g.consumables.len() - 1;
    let n_targets = if key == "c_aura" {
        1
    } else {
        highlight_limits(key).map(|(mx, _)| mx).unwrap_or(0)
    };
    let hand0: Vec<Card> = g.hand.clone();
    let jokers0: Vec<u64> = g.jokers.iter().map(|j| j.sort_id).collect();
    let ed0 = g.jokers.iter().filter(|j| j.edition.is_some()).count();
    let cons0 = g.consumables.len();
    let dollars0 = g.dollars;
    let hs0 = g.hand_size as f64;
    let lv0: Vec<(f64, f64, u32)> = HAND_TYPES
        .iter()
        .map(|&h| {
            let l = g.levels.get(h);
            (l.chips, l.mult, l.level)
        })
        .collect();
    let used = g.use_consumable(i, (0..n_targets).collect());
    let mut o = Obs { used, ..Default::default() };
    if !used {
        return o;
    }
    for b in &hand0 {
        match g.hand.iter().find(|a| a.sort_id == b.sort_id) {
            None => o.destroyed += 1.0,
            Some(a) => {
                if a.enhancement != b.enhancement {
                    if let Some(k) = ENH_ORDER.iter().position(|e| *e == a.enhancement) {
                        o.enh_to[k] += 1.0;
                    }
                }
                if a.suit != b.suit {
                    if let Some(k) = SUIT_ORDER.iter().position(|s| *s == a.suit) {
                        o.suit_to[k] += 1.0;
                    }
                }
                if a.id != b.id {
                    o.rank_changed += 1.0;
                    o.rank_up += (a.id - b.id) as f64;
                }
                if a.seal != b.seal {
                    if let Some(s) = a.seal {
                        if let Some(k) = SEAL_ORDER.iter().position(|x| *x == s) {
                            o.seal_to[k] += 1.0;
                        }
                    }
                }
                if a.edition != b.edition && a.edition.is_some() {
                    o.ed_added += 1.0;
                }
            }
        }
    }
    for a in &g.hand {
        if !hand0.iter().any(|b| b.sort_id == a.sort_id) {
            o.created_hand += 1.0;
            if (11..=13).contains(&a.id) {
                o.created_face += 1.0;
            }
            if a.id == 14 {
                o.created_ace += 1.0;
            }
            if a.enhancement != Enhancement::None {
                o.created_enh += 1.0;
            }
        }
    }
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    for a in &g.hand {
        mix(a.sort_id);
        mix(a.id as u64);
        mix(a.suit as u64 + 1);
        mix(a.enhancement as u64 + 7);
        mix(a.seal.map(|s| s as u64 + 1).unwrap_or(0));
        mix(a.edition.map(|e| e as u64 + 1).unwrap_or(0));
    }
    for j in &g.jokers {
        mix(j.sort_id);
        mix(j.edition.map(|e| e as u64 + 1).unwrap_or(0));
        for b in j.kind.key().bytes() {
            mix(b as u64);
        }
    }
    for k in &g.consumables {
        for b in k.key.bytes() {
            mix(b as u64);
        }
    }
    o.fp = h;
    o.money = g.dollars - dollars0;
    o.hand_size = g.hand_size as f64 - hs0;
    let after: Vec<u64> = g.jokers.iter().map(|j| j.sort_id).collect();
    o.j_created = after.iter().filter(|s| !jokers0.contains(s)).count() as f64;
    o.j_destroyed = jokers0.iter().filter(|s| !after.contains(s)).count() as f64;
    o.j_edition = (g.jokers.iter().filter(|j| j.edition.is_some()).count() as f64 - ed0 as f64).max(0.0);
    o.cons_created = (g.consumables.len() as f64 - (cons0 as f64 - 1.0)).max(0.0);
    for (k, &h) in HAND_TYPES.iter().enumerate() {
        let l = g.levels.get(h);
        let d = l.level as f64 - lv0[k].2 as f64;
        if d > 0.0 {
            o.lv_hands[k] = d;
            o.lv_chips = o.lv_chips.max(l.chips - lv0[k].0);
            o.lv_mult = o.lv_mult.max(l.mult - lv0[k].1);
        }
    }
    o
}

/// Hand-reviewed consumable flags `(name, lua, keys)`.
pub const CONSUMABLE_FLAGS: &[(&str, &str, &[&str])] = &[
    (
        "f_needs_joker",
        "card.lua:1534-1551 can_use_consumeable (Wheel of Fortune, Ectoplasm, Hex need an editionless joker; Ankh needs a joker and card_limit > 1)",
        &["c_wheel_of_fortune", "c_ectoplasm", "c_hex", "c_ankh"],
    ),
    (
        "f_needs_free_joker_slot",
        "card.lua:1565-1571 can_use_consumeable (Judgement, The Soul, Wraith create a joker) :1585-1592 check_use (Ankh refuses a full joker area)",
        &["c_judgement", "c_soul", "c_wraith", "c_ankh"],
    ),
    (
        "f_needs_free_cons_slot",
        "card.lua:1552-1561 can_use_consumeable (The Emperor, The High Priestess, The Fool create consumables)",
        &["c_fool", "c_emperor", "c_high_priestess"],
    ),
    (
        "f_has_downside",
        "card.lua:1424-1520 (Wraith sets $0, Ectoplasm -1 hand size, Ouija -1 hand size, Hex / Ankh destroy other jokers, Immolate / Familiar / Grim / Incantation destroy hand cards)",
        &["c_wraith", "c_ectoplasm", "c_ouija", "c_hex", "c_ankh", "c_immolate", "c_familiar", "c_grim", "c_incantation", "c_hanged_man"],
    ),
];

/// Reviewed probe expectations for consumables `(probe column, lua, keys)`.
pub const CONSUMABLE_REVIEWED: &[(&str, &str, &[&str])] = &[
    ("ct_enh_mult", "card.lua:1162 (Empress)", &["c_empress"]),
    ("ct_enh_bonus", "card.lua:1162 (Hierophant)", &["c_heirophant"]),
    ("ct_enh_wild", "card.lua:1162 (Lovers)", &["c_lovers"]),
    ("ct_enh_glass", "card.lua:1162 (Justice)", &["c_justice"]),
    ("ct_enh_steel", "card.lua:1162 (Chariot)", &["c_chariot"]),
    ("ct_enh_stone", "card.lua:1162 (Tower)", &["c_tower"]),
    ("ct_enh_gold", "card.lua:1162 (Devil)", &["c_devil"]),
    ("ct_enh_lucky", "card.lua:1162 (Magician)", &["c_magician"]),
    ("ct_suit_diamonds", "card.lua:1213 (Star)", &["c_star"]),
    ("ct_suit_clubs", "card.lua:1213 (Moon)", &["c_moon"]),
    ("ct_suit_hearts", "card.lua:1213 (Sun)", &["c_sun"]),
    ("ct_suit_spades", "card.lua:1213 (World)", &["c_world"]),
    ("ct_seal_gold", "card.lua:1236 (Talisman)", &["c_talisman"]),
    ("ct_seal_red", "card.lua:1236 (Deja Vu)", &["c_deja_vu"]),
    ("ct_seal_blue", "card.lua:1236 (Trance)", &["c_trance"]),
    ("ct_seal_purple", "card.lua:1236 (Medium)", &["c_medium"]),
    ("cp_all_hands", "card.lua:1269 (Black Hole)", &["c_black_hole"]),
    ("cj_created", "card.lua:1438 (Judgement) :1478 (Wraith) :1496 (The Soul) :1437 (Ankh copy)", &["c_judgement", "c_wraith", "c_soul", "c_ankh"]),
    ("cc_created", "card.lua:1380 (The Fool) :1420 (High Priestess) :1403 (Emperor)", &["c_fool", "c_high_priestess", "c_emperor"]),
];

pub fn build_consumable_table() -> DescTable {
    let mut keys: Vec<&'static str> = Vec::new();
    let mut recs = Vec::new();
    for (set_i, set) in [content::TAROTS, content::PLANETS, content::SPECTRALS].into_iter().enumerate() {
        for p in set {
            let mut r = Rec::default();
            consumable_row(p, set_i, &mut r);
            keys.push(p.key);
            recs.push(r);
        }
    }
    assemble(keys, recs)
}

fn consumable_row(p: &CenterProto, set_i: usize, r: &mut Rec) {
    let key = p.key;
    for (i, nm) in ["tarot", "planet", "spectral"].iter().enumerate() {
        r.flag("cs", format!("cs_{nm}"), set_i == i);
    }
    r.put("cs", "cs_cost", enc(p.cost as f64, 20.0));
    r.put("cs", "cfg_max_highlighted", enc_count(cfg_num(p.config_json, "max_highlighted").unwrap_or(0.0)));
    r.put("cs", "cfg_min_highlighted", enc_count(cfg_num(p.config_json, "min_highlighted").unwrap_or(0.0)));
    let seed = super::probe_seed();
    let open0 = consumable_obs(key, &seed, 1.0e9);
    let shut = consumable_obs(key, &seed, 0.0);
    let strip = |o: &Obs| Obs { fp: 0, ..o.clone() };
    let gated = strip(&open0) != strip(&shut);
    // Which seeds disagree tells what is random; the descriptor itself keeps only
    // what every seed agrees on (the element-wise minimum), so it never depends
    // on the seed.
    let others: Vec<Obs> = ["DESCPROBE-B", "DESCPROBE-C", "DESCPROBE-D", "DESCPROBE-E", "DESCPROBE-F"]
        .iter()
        .map(|s| consumable_obs(key, s, 1.0e9))
        .collect();
    let all: Vec<&Obs> = std::iter::once(&open0).chain(others.iter()).collect();
    let differs = |f: &dyn Fn(&Obs) -> f64| all.iter().any(|o| f(o) != f(all[0]));
    let rank_random = differs(&|o| o.rank_up);
    let suit_random = (0..4).any(|i| differs(&|o| o.suit_to[i]));
    let fp_random = all.iter().any(|o| o.fp != all[0].fp);
    let suit_changes = all.iter().map(|o| o.suit_to.iter().sum::<f64>()).fold(0.0, f64::max);
    let mut open = open0.clone();
    for i in 0..4 {
        open.suit_to[i] = all.iter().map(|o| o.suit_to[i]).fold(f64::INFINITY, f64::min);
    }
    if rank_random {
        open.rank_up = 0.0;
    }
    r.flag("cs", "c_usable_in_probe", open.used);
    for (i, nm) in super::jprobe::ENH_NAMES.iter().enumerate() {
        r.put("ct", format!("ct_enh_{nm}"), sg(open.enh_to[i]));
    }
    for (i, nm) in super::jprobe::SUIT_NAMES.iter().enumerate() {
        r.put("ct", format!("ct_suit_{nm}"), sg(open.suit_to[i]));
    }
    for (i, nm) in ["gold", "red", "blue", "purple"].iter().enumerate() {
        r.put("ct", format!("ct_seal_{nm}"), sg(open.seal_to[i]));
    }
    r.put("ct", "ct_rank_changed", sg(open.rank_changed));
    r.put("ct", "ct_rank_up", sg(open.rank_up));
    r.flag("ct", "ct_rank_random", rank_random);
    r.flag("ct", "ct_suit_random", suit_random);
    r.put("ct", "ct_suit_random_count", if suit_random { sg(suit_changes) } else { 0.0 });
    r.put("ct", "ct_edition_cards", sg(open.ed_added));
    r.put("ct", "ct_destroy", sg(open.destroyed));
    r.put("ct", "ct_create", sg(open.created_hand));
    r.put("ct", "ct_create_face", sg(open.created_face));
    r.put("ct", "ct_create_ace", sg(open.created_ace));
    r.put("ct", "ct_create_enhanced", sg(open.created_enh));
    r.put("cm", "cm_money", enc_dollars(open.money));
    r.put("cm", "cm_hand_size", sg(open.hand_size));
    r.put("cj", "cj_created", sg(open.j_created));
    r.put("cj", "cj_destroyed", sg(open.j_destroyed));
    r.put("cj", "cj_edition", sg(open.j_edition));
    r.put("cc", "cc_created", sg(open.cons_created));
    for (i, h) in HAND_TYPES.iter().enumerate() {
        r.flag("cp", format!("cp_hand_{}", h.name().to_lowercase().replace(' ', "_")), open.lv_hands[i] > 0.0);
    }
    r.flag("cp", "cp_all_hands", open.lv_hands.iter().all(|x| *x > 0.0));
    r.put("cp", "cp_chips_per_level", enc_chips(open.lv_chips));
    r.put("cp", "cp_mult_per_level", enc_mult(open.lv_mult));
    // Which hand the Planet names (engine table) must agree with the probe.
    let named = planet_hand(key);
    r.flag("cp", "cp_names_a_hand", named.is_some());
    r.flag("cl", "c_luck_gated", gated);
    r.put("cl", "c_luck_p", if gated { 1.0 / cfg_num(p.config_json, "extra").unwrap_or(1.0).max(1.0) } else { 0.0 });
    r.flag("cl", "c_random_outcome", fp_random);
    for (name, _lua, keys) in CONSUMABLE_FLAGS {
        r.flag("cf", *name, keys.contains(&key));
    }
}

// ---------------------------------------------------------------------------
// Vouchers.
// ---------------------------------------------------------------------------

const VOUCHER_FAMILIES: [&str; 16] = [
    "overstock", "clearance", "hone", "reroll", "crystal", "telescope", "grabber", "wasteful",
    "tarot", "planet", "seed", "blank", "magic", "hieroglyph", "directors", "paint",
];

fn voucher_snapshot(g: &Game) -> [f64; 14] {
    [
        g.round_resets_hands as f64,
        g.round_resets_discards as f64,
        g.hand_size as f64,
        g.joker_slots as f64,
        g.consumable_slots as f64,
        g.item_ctx.shop_joker_max as f64,
        g.interest_cap,
        g.item_ctx.tarot_rate,
        g.item_ctx.planet_rate,
        g.item_ctx.edition_rate,
        g.item_ctx.playing_card_rate,
        g.item_ctx.discount_percent,
        g.round_resets_reroll_cost,
        g.ante as f64,
    ]
}

/// Vouchers whose effect lives at a site the voucher probe cannot see (it only
/// diffs `voucher_snapshot` after `buy_voucher`): the Lua reference of the
/// effect and where the engine models it (hand-reviewed). Nothing here is
/// unmodelled any more.
pub const VOUCHER_UNMODELED: &[(&str, &str)] = &[
    ("v_telescope", "card.lua:1737 (the first Celestial Pack card is the most played hand's planet) - modelled in pack contents only"),
    ("v_observatory", "card.lua:2295-2298 (Planet cards held in the consumable area give x1.5 mult for their hand type) - modelled in scoring.rs / preview.rs (JokerGlobals::observatory)"),
    ("v_omen_globe", "card.lua:1731 (Arcana packs hold Spectral cards 20% of the time) - modelled in pack contents only"),
    ("v_directors_cut", "button_callbacks.lua:2786 (reroll the boss blind once per ante for $10) - modelled as Game::reroll_boss (engine API; the env masks the purchase, there is no action index)"),
    ("v_retcon", "button_callbacks.lua:2786 (reroll the boss blind unlimited times) - modelled as Game::reroll_boss (engine API; the env masks the purchase, there is no action index)"),
];

pub fn build_voucher_table() -> DescTable {
    let mut keys = Vec::new();
    let mut recs = Vec::new();
    let names = [
        "hands", "discards", "hand_size", "joker_slots", "cons_slots", "shop_slots", "interest_cap",
        "tarot_rate", "planet_rate", "edition_rate", "playing_card_rate", "discount", "reroll_cost", "ante",
    ];
    let scales = [S3, S3, S3, S3, S3, S3, 50.0, 30.0, 30.0, 4.0, 4.0, 50.0, 5.0, S3];
    for (i, p) in content::VOUCHERS.iter().enumerate() {
        let mut g = plain_game(1.0);
        to_shop(&mut g);
        g.dollars = 200.0;
        let seq = g.item_ctx.next_seq();
        let gc = GenCard {
            center_key: p.key.into(),
            front_key: None,
            edition: None,
            cost: p.cost as i64,
            todo_pick: None,
            eternal: false,
            perishable: false,
            rental: false,
            seq,
            couponed: false,
        };
        if let Some(s) = g.shop.as_mut() {
            s.voucher = Some(gc);
        }
        let before = voucher_snapshot(&g);
        let ok = g.buy_voucher();
        let after = voucher_snapshot(&g);
        let mut r = Rec::default();
        r.flag("vp", "v_redeemed_in_probe", ok);
        for k in 0..14 {
            r.put("vp", format!("v_{}", names[k]), enc(after[k] - before[k], scales[k]));
        }
        r.put("vp", "v_cost", enc(p.cost as f64, 20.0));
        r.flag("vp", "v_tier2", i % 2 == 1);
        for (f, nm) in VOUCHER_FAMILIES.iter().enumerate() {
            r.flag("vf", format!("v_family_{nm}"), i / 2 == f);
        }
        let k = p.key;
        // Effects living at sites a voucher-probe cannot see (Lua cites in
        // VOUCHER_UNMODELED / card.lua:1880-1971).
        r.flag("vx", "v_planet_pack_first", matches!(k, "v_telescope" | "v_observatory"));
        r.flag("vx", "v_spectral_in_arcana", k == "v_omen_globe");
        r.flag("vx", "v_planet_xmult", k == "v_observatory");
        r.flag("vx", "v_boss_reroll", matches!(k, "v_directors_cut" | "v_retcon"));
        keys.push(p.key);
        recs.push(r);
    }
    assemble(keys, recs)
}

/// Prerequisite voucher key of `key` (None for tier-1 vouchers). The upgrade
/// of each pair sits right after its base in `order` (game.lua:592-624
/// `requires`).
pub fn voucher_prerequisite(key: &str) -> Option<&'static str> {
    let i = content::VOUCHERS.iter().position(|v| v.key == key)?;
    if i % 2 == 1 {
        Some(content::VOUCHERS[i - 1].key)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Boosters.
// ---------------------------------------------------------------------------

pub fn build_booster_table() -> DescTable {
    let mut keys = Vec::new();
    let mut recs = Vec::new();
    for b in BOOSTERS {
        let mut g = plain_game(1.0);
        to_shop(&mut g);
        g.dollars = 200.0;
        let seq = g.item_ctx.next_seq();
        let gc = GenCard {
            center_key: b.key.into(),
            front_key: None,
            edition: None,
            cost: b.cost as i64,
            todo_pick: None,
            eternal: false,
            perishable: false,
            rental: false,
            seq,
            couponed: false,
        };
        if let Some(s) = g.shop.as_mut() {
            s.boosters = vec![gc];
        }
        let ok = g.buy_pack(0);
        let (n_cards, choices, dealt) = match (&g.pack, g.state) {
            (Some(p), State::PackOpen) => (p.cards.len(), p.choices_left, p.hand_dealt),
            _ => (0, 0, false),
        };
        let mut r = Rec::default();
        r.flag("pk", "pk_opened_in_probe", ok);
        for nm in ["Arcana", "Celestial", "Standard", "Buffoon", "Spectral"] {
            r.flag("pk", format!("pk_kind_{}", nm.to_lowercase()), b.kind == nm);
        }
        r.put("pk", "pk_cards", enc(n_cards as f64, 5.0));
        r.put("pk", "pk_choices", enc(choices as f64, 2.0));
        r.put("pk", "pk_pick_fraction", choices as f64 / (n_cards.max(1)) as f64);
        r.flag("pk", "pk_jumbo", b.name.contains("Jumbo"));
        r.flag("pk", "pk_mega", b.name.contains("Mega"));
        r.flag("pk", "pk_deals_hand", dealt);
        r.put("pk", "pk_cost", enc(b.cost as f64, 20.0));
        r.put("pk", "pk_weight", b.weight);
        keys.push(b.key);
        recs.push(r);
    }
    assemble(keys, recs)
}

// ---------------------------------------------------------------------------
// Enhancements.
// ---------------------------------------------------------------------------

pub fn build_enhancement_table() -> DescTable {
    let mut keys = Vec::new();
    let mut recs = Vec::new();
    for (i, p) in content::ENHANCEMENTS.iter().enumerate() {
        let e = ENH_ORDER[i];
        let mut card = c(7, Suit::Spades);
        card.enhancement = e;
        let certain = |card: &mut Card| {
            let mut rng = BalatroRng::new_preview();
            (card.get_chip_mult(&mut rng, 1.0e9), card.get_p_dollars(&mut rng, 1.0e9))
        };
        let (mult, dollars) = certain(&mut card.clone());
        let mut r = Rec::default();
        r.put("en", "m_chips", enc_chips(card.get_chip_bonus() - 7.0 * (e != Enhancement::Stone) as i32 as f64));
        r.put("en", "m_mult", enc_mult(mult));
        r.put("en", "m_xmult", super::enc_xmult(if card.get_chip_x_mult() > 0.0 { card.get_chip_x_mult() } else { 1.0 }));
        r.put("en", "m_dollars_played", enc_dollars(dollars));
        r.put("en", "m_held_xmult", super::enc_xmult(if card.get_chip_h_x_mult() > 0.0 { card.get_chip_h_x_mult() } else { 1.0 }));
        // Held at round end (gold): real round-end flow.
        let eor = {
            let run = |with: bool| {
                let mut g = plain_game(1.0);
                g.select_blind();
                let mut h = hand_with(vec![c(7, Suit::Hearts)]);
                if with {
                    h[0].enhancement = e;
                }
                g.hand = h;
                g.chips = g.blind.as_ref().unwrap().chips;
                let d0 = g.dollars;
                g.end_round();
                g.dollars - d0
            };
            run(true) - run(false)
        };
        r.put("en", "m_held_dollars_eor", enc_dollars(eor));
        r.flag("en", "m_wild", SUIT_ORDER.iter().all(|s| card.is_suit_flush_calc(*s, false)) && e == Enhancement::Wild);
        r.flag("en", "m_stone", e == Enhancement::Stone);
        let luck_p = |f: &dyn Fn(&mut Card, &mut BalatroRng, f64) -> f64| -> f64 {
            let base = {
                let mut cc = card;
                let mut rng = BalatroRng::new_preview();
                f(&mut cc, &mut rng, 1.0)
            };
            for &k in super::jprobe::ODDS_GRID.iter() {
                let mut cc = card;
                let mut rng = BalatroRng::new_preview();
                if f(&mut cc, &mut rng, k) != base {
                    return 1.0 / k;
                }
            }
            0.0
        };
        r.put("en", "m_luck_p_mult", luck_p(&|cc, rng, k| cc.get_chip_mult(rng, k)));
        r.put("en", "m_luck_p_dollars", luck_p(&|cc, rng, k| cc.get_p_dollars(rng, k)));
        // Glass breaks with probability 1/extra after scoring (card.lua:1100,
        // config extra = 4; scoring.rs Hook 5).
        r.put("en", "m_break_p", if e == Enhancement::Glass { 1.0 / cfg_num(p.config_json, "extra").unwrap_or(4.0) } else { 0.0 });
        keys.push(p.key);
        recs.push(r);
    }
    assemble(keys, recs)
}

// ---------------------------------------------------------------------------
// Blinds.
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Debug)]
struct BObs {
    hands_left: f64,
    discards_left: f64,
    hand_size: f64,
    deb_cards: f64,
    deb_jokers: f64,
    facedown: f64,
    forced: f64,
    shuffled: bool,
    blind_chips: f64,
    score1: f64,
    rej_small: bool,
    rej_repeat: bool,
    rej_other: bool,
    dollars1: f64,
    level_pair: f64,
    discard_pile1: f64,
    hand_n1: f64,
    facedown1: f64,
    deb_jokers1: f64,
}

fn boss_probe(boss: Option<&str>, face_heavy: bool) -> BObs {
    let mut g = match boss {
        Some(k) => boss_game(1.0e9, k),
        None => plain_game(1.0e9),
    };
    for _ in 0..5 {
        g.debug_add_joker("j_joker", None);
    }
    if face_heavy {
        // Half the deck becomes Kings so face-keyed blinds (The Mark) always
        // have something to flip.
        for (i, cd) in g.deck.cards.iter_mut().enumerate() {
            if i % 2 == 0 {
                cd.id = 13;
            }
        }
    }
    let order0: Vec<u64> = g.jokers.iter().map(|j| j.sort_id).collect();
    g.select_blind();
    let mut o = BObs::default();
    o.hands_left = g.hands_left as f64;
    o.discards_left = g.discards_left as f64;
    o.hand_size = g.hand.len() as f64;
    o.deb_cards = g.deck.cards.iter().chain(g.hand.iter()).filter(|c| c.debuff).count() as f64;
    o.deb_jokers = g.jokers.iter().filter(|j| j.debuff).count() as f64;
    o.facedown = g.hand.iter().filter(|c| c.face_down).count() as f64;
    o.forced = g.hand.iter().filter(|c| c.forced_selection).count() as f64;
    o.shuffled = g.jokers.iter().map(|j| j.sort_id).collect::<Vec<_>>() != order0;
    o.blind_chips = g.blind.as_ref().map(|b| b.chips).unwrap_or(0.0);
    // Play 1: Pair of 7s with Pair at level 2 and most-played = Pair.
    g.blind.as_mut().unwrap().chips = 1.0e9;
    g.levels.level_up(HandType::Pair, 1);
    g.most_played = HandType::Pair;
    g.dollars = 30.0;
    g.hand = hand_with(vec![c(7, Suit::Spades), c(7, Suit::Hearts)]);
    g.hands_left = 4;
    let d0 = g.dollars;
    let r1 = g.play(vec![0, 1]);
    o.score1 = r1.score;
    o.dollars1 = g.dollars - d0;
    o.level_pair = g.levels.get(HandType::Pair).level as f64;
    o.discard_pile1 = g.discard_pile.len() as f64;
    o.hand_n1 = g.hand.len() as f64;
    o.facedown1 = g.hand.iter().filter(|c| c.face_down).count() as f64;
    o.deb_jokers1 = g.jokers.iter().filter(|j| j.debuff).count() as f64;
    // Play 2: the same hand type again (The Eye).
    o.rej_small = r1.debuffed_hand;
    if g.state == State::SelectingHand {
        g.hand = hand_with(vec![c(7, Suit::Spades), c(7, Suit::Hearts)]);
        g.hands_left = 4;
        o.rej_repeat = g.play(vec![0, 1]).debuffed_hand && !r1.debuffed_hand;
    }
    // Play 3: a single card (Psychic: < 5 cards; The Mouth: other hand type).
    if g.state == State::SelectingHand {
        g.hand = hand_with(vec![c(13, Suit::Spades)]);
        g.hands_left = 4;
        let r3 = g.play(vec![0]);
        o.rej_other = r3.debuffed_hand && !r1.debuffed_hand;
    }
    o
}

/// Mean number of face-down cards after the deal / after the first play over
/// eight FIXED seeds on a face-heavy deck (the Wheel's roll and the deal itself
/// are random; the mean over a fixed seed list is deterministic and independent
/// of the probe seed).
fn facedown_mean(boss: Option<&str>) -> (f64, f64) {
    let seeds = ["FD0", "FD1", "FD2", "FD3", "FD4", "FD5", "FD6", "FD7"];
    let (mut a, mut b) = (0.0, 0.0);
    for s in seeds {
        let o = super::with_probe_seed(s, || boss_probe(boss, true));
        a += o.facedown;
        b += o.facedown1;
    }
    (a / seeds.len() as f64, b / seeds.len() as f64)
}

/// Hand-reviewed blind flags `(name, lua, keys)` - effects the probe also
/// sees where marked; the table keeps the flag for the ones it cannot.
pub const BLIND_FLAGS: &[(&str, &str, &[&str])] = &[
    ("bf_discards_random_held", "blind.lua:466 (The Hook discards 2 random held cards when a hand is played)", &["bl_hook"]),
    ("bf_debuffs_played_cards", "blind.lua:634 (The Pillar debuffs cards already played this ante)", &["bl_pillar"]),
    ("bf_draws_fixed", "blind.lua:391 (The Serpent: always draws 3 cards after a play or discard)", &["bl_serpent"]),
    ("bf_debuffs_random_joker", "blind.lua:488/:588/:647 (Crimson Heart debuffs a random joker each hand)", &["bl_final_heart"]),
    ("bf_debuffs_all_cards_until_sell", "blind.lua:650 (Verdant Leaf debuffs every card until a joker is sold)", &["bl_final_leaf"]),
    ("bf_shuffles_jokers", "blind.lua:190 (Amber Acorn flips and shuffles the jokers)", &["bl_final_acorn"]),
    ("bf_forces_a_card", "blind.lua:574 (Cerulean Bell forces one card to be selected)", &["bl_final_bell"]),
    ("bf_face_down", "blind.lua:608-617 (Wheel 1/7 per card, House first hand, Mark face cards, Fish after a play)", &["bl_wheel", "bl_house", "bl_mark", "bl_fish"]),
    ("bf_money_penalty", "blind.lua:497 (Tooth -$1 per card played) :560 (Ox: $0 when the most-played hand is played)", &["bl_tooth", "bl_ox"]),
    ("bf_halves_base_score", "blind.lua:512 (The Flint halves base chips and mult)", &["bl_flint"]),
    ("bf_hand_type_lock", "blind.lua:157 (Eye: no repeat hand types) :173 (Mouth: one hand type) :550 (Arm: lowers the hand level)", &["bl_eye", "bl_mouth", "bl_arm"]),
    ("bf_play_size_lock", "blind.lua (Psychic: hands of fewer than 5 cards score 0)", &["bl_psychic"]),
];

pub fn build_blind_table() -> DescTable {
    let base = boss_probe(None, false);
    let base_fh = facedown_mean(None);
    let mut keys = Vec::new();
    let mut recs = Vec::new();
    for p in content::BLINDS {
        let mut r = Rec::default();
        r.put("bl", "bl_chip_mult", enc(p.mult - 1.0, 5.0));
        r.put("bl", "bl_reward", enc_dollars(p.dollars as f64));
        r.flag("bl", "bl_is_boss", p.boss);
        r.flag("bl", "bl_showdown", p.boss_showdown);
        r.put("bl", "bl_min_ante", enc(p.boss_min as f64, 10.0));
        let (o, bs) = if p.boss {
            let st = crate::scoring::BossState::new(p.key);
            (boss_probe(Some(p.key), false), Some(st))
        } else {
            (base.clone(), None)
        };
        let fh = if p.boss { facedown_mean(Some(p.key)) } else { base_fh };
        let suit_names = super::jprobe::SUIT_NAMES;
        for (i, s) in SUIT_ORDER.iter().enumerate() {
            r.flag("bd", format!("bl_debuff_{}", suit_names[i]), bs.as_ref().is_some_and(|b| b.debuff_suit == Some(*s)));
        }
        r.flag("bd", "bl_debuff_face", bs.as_ref().is_some_and(|b| b.debuff_face));
        r.put("bd", "bl_min_hand_cards", enc(bs.as_ref().and_then(|b| b.h_size_ge).unwrap_or(0) as f64, 5.0));
        // Probe deltas against the plain Small Blind run.
        r.put("bs", "bl_hands", sg(o.hands_left - base.hands_left));
        r.put("bs", "bl_discards", sg(o.discards_left - base.discards_left));
        r.put("bs", "bl_hand_size", sg(o.hand_size - base.hand_size));
        r.put("bs", "bl_debuffed_cards", ((o.deb_cards - base.deb_cards) / 52.0).clamp(0.0, 1.0));
        r.put("bs", "bl_debuffed_jokers", sg(o.deb_jokers - base.deb_jokers));
        r.put("bs", "bl_face_down", sg(fh.0 - base_fh.0));
        r.put("bs", "bl_forced_cards", sg(o.forced - base.forced));
        r.flag("bs", "bl_shuffles_jokers", o.shuffled && !base.shuffled);
        r.put("bp", "bl_score_ratio_ln", enc_gain(((o.score1 + 1.0) / (base.score1 + 1.0)).ln()));
        r.flag("bp", "bl_rejects_small_hand", o.rej_small && !base.rej_small);
        r.flag("bp", "bl_rejects_repeat_type", o.rej_repeat && !base.rej_repeat);
        r.put("bp", "bl_dollars_on_play", enc_dollars(o.dollars1 - base.dollars1));
        r.put("bp", "bl_level_loss", sg(o.level_pair - base.level_pair));
        r.put("bp", "bl_discards_held", sg(o.discard_pile1 - base.discard_pile1));
        r.put("bp", "bl_hand_after_play", sg(o.hand_n1 - base.hand_n1));
        r.put("bp", "bl_face_down_after_play", sg(fh.1 - base_fh.1));
        r.flag("bp", "bl_rejects_other_type", o.rej_other && !base.rej_other);
        r.put("bp", "bl_debuffed_jokers_after_play", sg(o.deb_jokers1 - base.deb_jokers1));
        for (name, _lua, ks) in BLIND_FLAGS {
            r.flag("bf", *name, ks.contains(&p.key));
        }
        keys.push(p.key);
        recs.push(r);
    }
    assemble(keys, recs)
}

// ---------------------------------------------------------------------------
// Tags.
// ---------------------------------------------------------------------------

// "modeled in sim" comes from `crate::game::tag_is_modeled` (engine/src/game/tags.rs,
// all 24 skip tags since the tag wave); there is no second list to drift.

/// Hand-reviewed tag flags `(name, lua, keys)` (tag.lua).
pub const TAG_FLAGS: &[(&str, &str, &[&str])] = &[
    ("tf_gives_joker", "tag.lua:346 (Rare) :369 (Uncommon) :134 (Top-up: 2 commons) :269 (Buffoon pack)", &["tag_rare", "tag_uncommon", "tag_top_up", "tag_buffoon"]),
    ("tf_gives_pack", "tag.lua:209 (Charm) :224 (Meteor) :239 (Ethereal) :254 (Standard) :269 (Buffoon): a free pack opened at the next blind choice", &["tag_charm", "tag_meteor", "tag_ethereal", "tag_standard", "tag_buffoon"]),
    ("tf_gives_voucher", "tag.lua:303 (Voucher Tag: one more voucher in the next shop)", &["tag_voucher"]),
    ("tf_rerolls_boss", "tag.lua:284 (Boss Tag: rerolls the boss blind)", &["tag_boss"]),
    ("tf_shop_free", "tag.lua:448 (Coupon: initial shop cards and packs are free)", &["tag_coupon"]),
    ("tf_free_rerolls", "tag.lua:383 (D6: rerolls start at $0)", &["tag_d_six"]),
    ("tf_copies_tag", "tag.lua:320 (Double Tag: the next tag taken is copied)", &["tag_double"]),
    ("tf_edition_shop_joker", "tag.lua:398-431 (Foil / Holo / Polychrome / Negative: the next shop joker gets the edition)", &["tag_foil", "tag_holo", "tag_polychrome", "tag_negative"]),
    ("tf_pays_money", "tag.lua:118 (Investment $25 after the boss) :149 (Skip $5 per skipped blind) :158 (Garbage) :167 (Handy) :176 (Economy)", &["tag_investment", "tag_skip", "tag_garbage", "tag_handy", "tag_economy"]),
    ("tf_levels_hand", "tag.lua:191 (Orbital: +3 levels to a random hand)", &["tag_orbital"]),
    ("tf_hand_size", "tag.lua:335 (Juggle: +3 hand size next round)", &["tag_juggle"]),
];

pub fn build_tag_table() -> DescTable {
    let mut keys = Vec::new();
    let mut recs = Vec::new();
    let types = [
        "immediate", "new_blind_choice", "store_joker_create", "store_joker_modify", "eval", "voucher_add",
        "shop_final_pass", "tag_add", "round_start_bonus", "shop_start",
    ];
    for p in content::TAGS {
        let mut r = Rec::default();
        let ty = cfg_str(p.config_json, "type").unwrap_or("");
        for t in types {
            r.flag("tt", format!("tt_{t}"), ty == t);
        }
        r.put("tc", "tc_dollars", enc_dollars(cfg_num(p.config_json, "dollars").unwrap_or(0.0)));
        r.put("tc", "tc_per_skip", enc_dollars(cfg_num(p.config_json, "skip_bonus").unwrap_or(0.0)));
        r.put("tc", "tc_per_hand", enc_dollars(cfg_num(p.config_json, "dollars_per_hand").unwrap_or(0.0)));
        r.put("tc", "tc_per_discard", enc_dollars(cfg_num(p.config_json, "dollars_per_discard").unwrap_or(0.0)));
        r.put("tc", "tc_money_cap", enc_dollars(cfg_num(p.config_json, "max").unwrap_or(0.0)));
        r.put("tc", "tc_spawn_jokers", enc_count(cfg_num(p.config_json, "spawn_jokers").unwrap_or(0.0)));
        r.put("tc", "tc_levels", enc_count(cfg_num(p.config_json, "levels").unwrap_or(0.0)));
        r.put("tc", "tc_hand_size", enc_count(cfg_num(p.config_json, "h_size").unwrap_or(0.0)));
        // NOTE: the prototype `odds` field (Rare 3, Negative 5, Foil 2, ...) is
        // NOT exported: tag.lua never reads it (the store_joker_create /
        // store_joker_modify branches, tag.lua:344-431, always fire).
        let ed = cfg_str(p.config_json, "edition").unwrap_or("");
        for e in ["foil", "holo", "polychrome", "negative"] {
            r.flag("tc", format!("tc_edition_{e}"), ed == e);
        }
        r.put("tc", "tc_min_ante", enc(p.min_ante as f64, 10.0));
        r.flag("tm", "tm_modeled_in_sim", crate::game::tag_is_modeled(p.key));
        for (name, _lua, ks) in TAG_FLAGS {
            r.flag("tf", *name, ks.contains(&p.key));
        }
        keys.push(p.key);
        recs.push(r);
    }
    assemble(keys, recs)
}

#[allow(dead_code)]
fn _unused() {
    let _ = base_globals(1.0);
    let _ = (card_cost, center_cost, en);
}
