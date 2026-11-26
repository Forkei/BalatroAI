//! Semantic descriptor tables (docs/V4_DESIGN.md decision D10).
//!
//! The agent knows a joker only through a learned id embedding. A human reads
//! the card. This module builds a FIXED descriptor vector per catalog item that
//! states what the item DOES, derived from the engine itself so it cannot drift
//! from the simulation:
//!
//! * **Probe layer (primary, jokers)** - [`jprobe`] runs the engine's own
//!   `calculate_joker_at` over a fixed battery of synthetic, RNG-free contexts
//!   (12 canonical hand types, every rank / suit / enhancement as a scored card,
//!   held cards, retriggers, a second joker, dependence on ~20 game-state
//!   variables, luck gates) and [`jflow`] drives a real `Game` through
//!   add-to-deck / blind start / play / discard / round end / sell / skip /
//!   reroll / pack / consumable flows and diffs what changed against a baseline
//!   run without the joker, plus "state after N triggers" scaling probes.
//! * **Flag layer (secondary)** - [`jflags`]: what probes cannot see (rule
//!   changers, boss/blind interaction, ...), each flag cited to a card.lua
//!   line. Prototype fields (rarity, cost, blueprint / eternal / perishable
//!   compat) come straight from `content.rs`.
//! * [`others`]: the lighter versions for consumables, vouchers, boosters,
//!   boss blinds and tags (probe where a `Game` can run it, hand-reviewed
//!   flags with Lua cites otherwise).
//!
//! Everything here only READS engine behaviour. No RNG stream of any real run is
//! touched: L1 probes use [`crate::rng::BalatroRng::new_preview`], L2 probes run
//! on throw-away `Game`s built from the fixed seed [`PROBE_SEED`].
//!
//! Encoders are fixed odd, monotone log scales (see [`enc`]); the scale
//! constants are part of the table contract and listed in docs/DESCRIPTORS.md.

pub mod jflags;
pub mod jflow;
pub mod jprobe;
pub mod others;

use std::sync::OnceLock;

/// Seed of every throw-away `Game` a probe builds. Changing it must not change
/// any descriptor (probes only read RNG-insensitive aggregates); the
/// determinism test checks that explicitly.
pub const PROBE_SEED: &str = "DESCPROBE";

thread_local! {
    static SEED_OVERRIDE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The seed probe games are built from: [`PROBE_SEED`] unless a test overrides
/// it for the current thread with [`with_probe_seed`].
pub fn probe_seed() -> String {
    SEED_OVERRIDE.with(|s| s.borrow().clone()).unwrap_or_else(|| PROBE_SEED.to_string())
}

/// Run `f` with the probe games of THIS thread built from `seed` (the tests use
/// it to prove the tables do not depend on any RNG outcome).
pub fn with_probe_seed<R>(seed: &str, f: impl FnOnce() -> R) -> R {
    let prev = SEED_OVERRIDE.with(|s| s.borrow_mut().replace(seed.to_string()));
    let r = f();
    SEED_OVERRIDE.with(|s| *s.borrow_mut() = prev);
    r
}

/// One descriptor column.
#[derive(Clone, Debug, PartialEq)]
pub struct Col {
    pub name: String,
    /// Column group ("hand", "card", "held", "retrig", ... "flag", "proto").
    pub group: &'static str,
}

/// A static descriptor table: `rows[i]` describes `keys[i]`.
#[derive(Clone, Debug)]
pub struct DescTable {
    pub keys: Vec<&'static str>,
    pub cols: Vec<Col>,
    pub rows: Vec<Vec<f32>>,
}

impl DescTable {
    pub fn dim(&self) -> usize {
        self.cols.len()
    }
    pub fn col_index(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|c| c.name == name)
    }
    pub fn row_index(&self, key: &str) -> Option<usize> {
        self.keys.iter().position(|k| *k == key)
    }
    /// Value of column `name` for item `key`.
    pub fn get(&self, key: &str, name: &str) -> Option<f32> {
        Some(self.rows[self.row_index(key)?][self.col_index(name)?])
    }
    /// `(column, value)` of every non-zero entry of a row.
    pub fn nonzero(&self, key: &str) -> Vec<(&str, f32)> {
        let Some(r) = self.row_index(key) else { return vec![] };
        self.cols
            .iter()
            .zip(&self.rows[r])
            .filter(|(_, v)| **v != 0.0)
            .map(|(c, v)| (c.name.as_str(), *v))
            .collect()
    }
}

/// Row builder: columns are pushed in a fixed order; the names of the first row
/// define the table and every other row is asserted to match.
#[derive(Default)]
pub struct Rec {
    pub cols: Vec<Col>,
    pub vals: Vec<f32>,
}

impl Rec {
    pub fn put(&mut self, group: &'static str, name: impl Into<String>, v: f64) {
        debug_assert!(v.is_finite(), "non-finite descriptor value");
        self.cols.push(Col { name: name.into(), group });
        self.vals.push(v as f32);
    }
    pub fn flag(&mut self, group: &'static str, name: impl Into<String>, b: bool) {
        self.put(group, name, if b { 1.0 } else { 0.0 });
    }
}

/// Assemble rows (each a `Rec`) into a table, asserting identical column layout.
pub fn assemble(keys: Vec<&'static str>, recs: Vec<Rec>) -> DescTable {
    assert_eq!(keys.len(), recs.len());
    let cols = recs.first().map(|r| r.cols.clone()).unwrap_or_default();
    {
        let mut seen = std::collections::HashSet::new();
        for c in &cols {
            assert!(seen.insert(c.name.as_str()), "duplicate descriptor column name {}", c.name);
        }
    }
    let mut rows = Vec::with_capacity(recs.len());
    for (k, r) in keys.iter().zip(recs) {
        assert_eq!(r.cols, cols, "column layout of {k} differs from the first row");
        rows.push(r.vals);
    }
    DescTable { keys, cols, rows }
}

// ---------------------------------------------------------------------------
// Fixed encoders.
// ---------------------------------------------------------------------------

/// Signed log scale: `sign(x) * ln(1+|x|) / ln(1+s)` - reaches 1.0 at `|x| = s`,
/// is 0 at 0, odd and strictly monotone. Not clipped (a value far above `s` goes
/// above 1 logarithmically).
pub fn enc(x: f64, s: f64) -> f64 {
    let a = x.abs();
    x.signum() * (1.0 + a).ln() / (1.0 + s).ln() * if a == 0.0 { 0.0 } else { 1.0 }
}

pub const S_CHIPS: f64 = 300.0;
pub const S_MULT: f64 = 50.0;
/// Scale of `xmult - 1` (x4 -> 1.0).
pub const S_XMULT: f64 = 3.0;
pub const S_DOLLARS: f64 = 20.0;
pub const S_COUNT: f64 = 5.0;
pub const S_SMALL: f64 = 3.0;

/// Encoders for the four scoring quantities (chips, +mult, xmult, dollars).
pub fn enc_chips(x: f64) -> f64 {
    enc(x, S_CHIPS)
}
pub fn enc_mult(x: f64) -> f64 {
    enc(x, S_MULT)
}
/// `x` is the multiplier itself (1.0 = no effect).
pub fn enc_xmult(x: f64) -> f64 {
    enc(x - 1.0, S_XMULT)
}
pub fn enc_dollars(x: f64) -> f64 {
    enc(x, S_DOLLARS)
}
pub fn enc_count(x: f64) -> f64 {
    enc(x, S_COUNT)
}
/// Reference scoring state for the "relative score gain" currency: a mid-run
/// hand of 100 chips x 10 mult.
pub const REF_CHIPS: f64 = 100.0;
pub const REF_MULT: f64 = 10.0;

/// Natural-log relative score gain of `(+chips, +mult, xmult)` at the reference
/// state: `ln((C+c)(M+m)x / (C M))`. Positive for any boost, negative for a
/// malus, exactly 0 for no effect.
pub fn gain(chips: f64, mult: f64, xmult: f64) -> f64 {
    let c = (REF_CHIPS + chips).max(1.0);
    let m = (REF_MULT + mult).max(0.1);
    let x = if xmult > 0.0 { xmult } else { 1.0 };
    (c * m * x / (REF_CHIPS * REF_MULT)).ln()
}

/// Clip a gain-like quantity to +-1.5 (gain 1.5 = score x4.5).
pub fn enc_gain(g: f64) -> f64 {
    g.clamp(-1.5, 1.5)
}

// ---------------------------------------------------------------------------
// Lazily built static tables.
// ---------------------------------------------------------------------------

/// Joker descriptor table (150 rows, `content::JOKERS` order). Built once.
pub fn joker_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(build_joker_table_fresh)
}

/// Build the joker table from scratch (the cached [`joker_table`] calls this once).
pub fn build_joker_table_fresh() -> DescTable {
    let keys: Vec<&'static str> = crate::content::JOKERS.iter().map(|j| j.key).collect();
    let recs: Vec<Rec> = keys
        .iter()
        .map(|k| {
            let mut r = Rec::default();
            jprobe::probe_joker(k, &mut r);
            jflow::flow_joker(k, &mut r);
            jflags::flags_joker(k, &mut r);
            r
        })
        .collect();
    assemble(keys, recs)
}

/// Consumable table: tarots, planets, spectrals (content order).
pub fn consumable_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_consumable_table)
}
/// Voucher table (content::VOUCHERS order).
pub fn voucher_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_voucher_table)
}
/// Booster-pack table (item_gen::BOOSTERS order).
pub fn booster_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_booster_table)
}
/// Enhancement-center table (content::ENHANCEMENTS order).
pub fn enhancement_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_enhancement_table)
}
/// Boss/blind table (content::BLINDS order, includes Small and Big).
pub fn blind_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_blind_table)
}
/// Tag table (content::TAGS order).
pub fn tag_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(others::build_tag_table)
}

/// Catalog-aligned table: row `i` describes catalog id `i` (id 0 = padding,
/// then `c_base`, jokers, tarots, planets, spectrals, vouchers, boosters,
/// enhancements - the order of `engine-py/src/catalog.rs`). Columns are the
/// concatenation of the per-class tables, each prefixed by its class
/// (`j:` joker, `c:` consumable, `v:` voucher, `p:` booster pack, `m:`
/// enhancement, `b:` base card); a row is zero outside its own class block, so
/// no column is shared between classes.
pub fn catalog_table() -> &'static DescTable {
    static T: OnceLock<DescTable> = OnceLock::new();
    T.get_or_init(build_catalog_table)
}

/// Class prefixes of [`catalog_table`] columns, in block order.
pub const CATALOG_CLASSES: [&str; 6] = ["b", "j", "c", "v", "p", "m"];

fn build_catalog_table() -> DescTable {
    let jok = joker_table();
    let con = consumable_table();
    let vou = voucher_table();
    let boo = booster_table();
    let enh = enhancement_table();
    let blocks: Vec<(&str, Vec<Col>)> = vec![
        ("b", vec![Col { name: "is_base_card".into(), group: "base" }]),
        ("j", jok.cols.clone()),
        ("c", con.cols.clone()),
        ("v", vou.cols.clone()),
        ("p", boo.cols.clone()),
        ("m", enh.cols.clone()),
    ];
    let mut cols: Vec<Col> = Vec::new();
    let mut offs: Vec<usize> = Vec::new();
    for (pre, cs) in &blocks {
        offs.push(cols.len());
        for c in cs {
            cols.push(Col { name: format!("{pre}:{}", c.name), group: c.group });
        }
    }
    let d = cols.len();
    let mut keys: Vec<&'static str> = vec!["", "c_base"];
    let mut rows: Vec<Vec<f32>> = vec![vec![0.0; d], {
        let mut r = vec![0.0; d];
        r[offs[0]] = 1.0;
        r
    }];
    let mut push = |t: &DescTable, block: usize| {
        for (k, row) in t.keys.iter().zip(&t.rows) {
            let mut r = vec![0.0f32; d];
            r[offs[block]..offs[block] + row.len()].copy_from_slice(row);
            keys.push(k);
            rows.push(r);
        }
    };
    push(jok, 1);
    push(con, 2);
    push(vou, 3);
    push(boo, 4);
    push(enh, 5);
    DescTable { keys, cols, rows }
}

/// Blind table with a leading all-zero padding row: row `i` is blind id `i`
/// (`catalog::blind_id`, 1-based, 0 = none).
pub fn blind_table_padded() -> DescTable {
    let t = blind_table();
    let mut keys: Vec<&'static str> = vec![""];
    keys.extend(t.keys.iter());
    let mut rows = vec![vec![0.0f32; t.dim()]];
    rows.extend(t.rows.iter().cloned());
    DescTable { keys, cols: t.cols.clone(), rows }
}

/// Display name of any catalog / blind / tag key ("" if unknown).
pub fn item_name(key: &str) -> String {
    use crate::content as c;
    for set in [c::JOKERS, c::TAROTS, c::PLANETS, c::SPECTRALS, c::VOUCHERS, c::ENHANCEMENTS] {
        if let Some(p) = set.iter().find(|p| p.key == key) {
            return p.name.to_string();
        }
    }
    if let Some(b) = crate::item_gen::BOOSTERS.iter().find(|b| b.key == key) {
        return b.name.to_string();
    }
    if let Some(b) = c::BLINDS.iter().find(|b| b.key == key) {
        return b.name.to_string();
    }
    if let Some(t) = c::TAGS.iter().find(|t| t.key == key) {
        return t.name.to_string();
    }
    if key == "c_base" {
        return "Base Card".to_string();
    }
    String::new()
}

/// Human-readable audit dump of a table, one line per item:
/// `key,name,n_nonzero,"col=val;col=val;..."` (booleans print as `col`).
pub fn csv_rows(t: &DescTable) -> String {
    let mut s = String::from("key,name,n_nonzero,nonzero_columns\n");
    for (k, row) in t.keys.iter().zip(&t.rows) {
        if k.is_empty() {
            continue;
        }
        let nz: Vec<String> = t
            .cols
            .iter()
            .zip(row)
            .filter(|(_, v)| **v != 0.0)
            .map(|(c, v)| if *v == 1.0 { c.name.clone() } else { format!("{}={:.3}", c.name, v) })
            .collect();
        s.push_str(&format!("{},\"{}\",{},\"{}\"\n", k, item_name(k), nz.len(), nz.join(";")));
    }
    s
}

/// Column listing of a table: `index,name,group`.
pub fn csv_columns(t: &DescTable) -> String {
    let mut s = String::from("index,name,group\n");
    for (i, c) in t.cols.iter().enumerate() {
        s.push_str(&format!("{},{},{}\n", i, c.name, c.group));
    }
    s
}

/// All audit dumps `(file name, contents)` shipped under docs/descriptors/.
pub fn audit_files() -> Vec<(&'static str, String)> {
    vec![
        ("jokers.csv", csv_rows(joker_table())),
        ("consumables.csv", csv_rows(consumable_table())),
        ("vouchers.csv", csv_rows(voucher_table())),
        ("boosters.csv", csv_rows(booster_table())),
        ("enhancements.csv", csv_rows(enhancement_table())),
        ("blinds.csv", csv_rows(blind_table())),
        ("tags.csv", csv_rows(tag_table())),
        ("columns_jokers.csv", csv_columns(joker_table())),
        ("columns_consumables.csv", csv_columns(consumable_table())),
        ("columns_vouchers.csv", csv_columns(voucher_table())),
        ("columns_boosters.csv", csv_columns(booster_table())),
        ("columns_enhancements.csv", csv_columns(enhancement_table())),
        ("columns_blinds.csv", csv_columns(blind_table())),
        ("columns_tags.csv", csv_columns(tag_table())),
    ]
}
