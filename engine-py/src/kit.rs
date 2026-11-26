//! `start_kit` env config: a run that starts holding jokers / consumables /
//! vouchers / money (see `balatro_engine::start_kit` for what the engine
//! reproduces from the real Challenge-mode start).
//!
//! Two forms of the config value:
//! * explicit: `{"jokers": ["j_baron", {"id": "j_mime", "edition": "negative",
//!   "eternal": true}], "vouchers": [...], "consumables": [...], "dollars": 10}`
//!   - the same kit in every episode;
//! * sampler: `{"prob": 0.3, "n_jokers": [w0, w1, ..], "n_vouchers": [..],
//!   "n_consumables": [..], "dollars_max": 15}` - a kit drawn per episode from
//!   a hash of the episode seed with its own salts (never from the game's RNG
//!   streams), so the same seed + config always gives the same kit.

use balatro_engine::content;
use balatro_engine::jokers::Joker;
use balatro_engine::start_kit::{
    deck_start_slots, parse_edition, voucher_requires, KitJoker, StartKit,
};

use crate::core::{fnv1a, mix_choice};
use crate::spec::{MAX_CONS, MAX_JOKERS};

/// Salts of the kit draws (one per decision, so adding a field to a sampler
/// never shifts the others).
pub const MIX_SALT_KIT_GATE: u64 = 0x4B49_5447_4154_0010;
pub const MIX_SALT_KIT_NJ: u64 = 0x4B49_544E_4A4B_0011;
pub const MIX_SALT_KIT_NV: u64 = 0x4B49_544E_5643_0012;
pub const MIX_SALT_KIT_NC: u64 = 0x4B49_544E_4343_0013;
pub const MIX_SALT_KIT_JOKER: u64 = 0x4B49_544A_4F4B_0014;
pub const MIX_SALT_KIT_VOUCHER: u64 = 0x4B49_5456_4F55_0015;
pub const MIX_SALT_KIT_CONS: u64 = 0x4B49_5443_4F4E_0016;
pub const MIX_SALT_KIT_DOLLARS: u64 = 0x4B49_5444_4F4C_0017;

/// Largest number of items a sampler count weight list may name.
pub const MAX_KIT_COUNT: usize = 10;

#[derive(Clone, Debug, PartialEq)]
pub struct KitSampler {
    /// Probability that an episode gets a kit (>= 1 always, <= 0 never).
    pub prob: f64,
    /// Weights over the number of jokers (index = count).
    pub n_jokers: Vec<f64>,
    /// Weights over the number of sampled vouchers (a tier-2 brings its
    /// tier-1 on top).
    pub n_vouchers: Vec<f64>,
    /// Weights over the number of consumables.
    pub n_consumables: Vec<f64>,
    /// Starting money delta, uniform integer in `0..=dollars_max`.
    pub dollars_max: u32,
    /// Whether the voucher draw may pick Hieroglyph / Petroglyph. They are
    /// left out by default: redeeming one at the start puts the run at ante 0
    /// (-1 with Petroglyph) with a hand (discard) less, so the episode would
    /// start with free progress and is not a legal start (the ante counter
    /// the trainer's seed pool and the `[kits]` line read is shifted).
    pub ante_shift_vouchers: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum KitConfig {
    Explicit(StartKit),
    Sampler(KitSampler),
}

/// One 64-bit draw, a pure function of `(seed, salt, k)`: FNV-1a(seed) ^ salt
/// through a splitmix64 step (the construction of `core::mix_choice`).
fn draw(seed: &str, salt: u64, k: u64) -> u64 {
    let mut x = (fnv1a(seed) ^ salt ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unit(seed: &str, salt: u64) -> f64 {
    (draw(seed, salt, 0) >> 11) as f64 / (1u64 << 53) as f64
}

/// `n` distinct indices of `0..len`, uniformly (partial Fisher-Yates).
fn pick_distinct(seed: &str, salt: u64, n: usize, len: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..len).collect();
    let n = n.min(len);
    for i in 0..n {
        let j = i + (draw(seed, salt, i as u64 + 1) % (len - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx.truncate(n);
    idx
}

/// Every joker the engine implements (all rarities, legendary included).
pub fn kit_joker_pool() -> Vec<&'static str> {
    content::JOKERS
        .iter()
        .filter(|c| Joker::by_key(c.key).is_some())
        .map(|c| c.key)
        .collect()
}

pub fn kit_voucher_pool() -> Vec<&'static str> {
    content::VOUCHERS.iter().map(|c| c.key).collect()
}

/// The vouchers that move the ante counter when redeemed (Hieroglyph -1,
/// Petroglyph -1 on top).
pub const ANTE_SHIFT_VOUCHERS: [&str; 2] = ["v_hieroglyph", "v_petroglyph"];

/// The voucher pool a sampler draws from.
pub fn sampler_voucher_pool(ante_shift_vouchers: bool) -> Vec<&'static str> {
    kit_voucher_pool()
        .into_iter()
        .filter(|k| ante_shift_vouchers || !ANTE_SHIFT_VOUCHERS.contains(k))
        .collect()
}

pub fn kit_consumable_pool() -> Vec<&'static str> {
    content::TAROTS
        .iter()
        .chain(content::PLANETS)
        .chain(content::SPECTRALS)
        .map(|c| c.key)
        .collect()
}

impl KitSampler {
    /// The kit of the episode with this `seed` on deck index `deck_idx`
    /// (`None` = plain start). Counts are clamped to what a legal start can
    /// hold: the deck's joker slots (+1 Antimatter), the deck's free consumable
    /// slots (+1 Crystal Ball).
    pub fn kit_for(&self, seed: &str, deck_idx: u8) -> Option<StartKit> {
        if self.prob < 1.0 && !(unit(seed, MIX_SALT_KIT_GATE) < self.prob) {
            return None;
        }
        let deck_key = content::BACKS.get(deck_idx as usize).map(|b| b.key).unwrap_or("b_red");
        let (joker_slots, cons_free) = deck_start_slots(deck_key);
        let mut kit = StartKit::default();

        // Vouchers first: they can add slots.
        let nv = mix_choice(seed, MIX_SALT_KIT_NV, &self.n_vouchers);
        let pool_v = sampler_voucher_pool(self.ante_shift_vouchers);
        for i in pick_distinct(seed, MIX_SALT_KIT_VOUCHER, nv, pool_v.len()) {
            let v = pool_v[i];
            if let Some(t1) = voucher_requires(v) {
                if !kit.vouchers.iter().any(|k| k == t1) {
                    kit.vouchers.push(t1.to_string());
                }
            }
            if !kit.vouchers.iter().any(|k| k == v) {
                kit.vouchers.push(v.to_string());
            }
        }
        let has = |k: &str| kit.vouchers.iter().any(|v| v == k);
        let joker_cap = joker_slots + usize::from(has("v_antimatter"));
        let cons_cap = cons_free + usize::from(has("v_crystal_ball"));

        let nj = mix_choice(seed, MIX_SALT_KIT_NJ, &self.n_jokers).min(joker_cap);
        let pool_j = kit_joker_pool();
        for i in pick_distinct(seed, MIX_SALT_KIT_JOKER, nj, pool_j.len()) {
            kit.jokers.push(KitJoker::plain(pool_j[i]));
        }
        let nc = mix_choice(seed, MIX_SALT_KIT_NC, &self.n_consumables).min(cons_cap);
        let pool_c = kit_consumable_pool();
        for i in 0..nc {
            // With replacement: two Fools or two Mercurys are legal.
            kit.consumables
                .push(pool_c[(draw(seed, MIX_SALT_KIT_CONS, i as u64 + 1) % pool_c.len() as u64) as usize].to_string());
        }
        if self.dollars_max > 0 {
            kit.dollars = (draw(seed, MIX_SALT_KIT_DOLLARS, 0) % (self.dollars_max as u64 + 1)) as f64;
        }
        if kit.is_empty() { None } else { Some(kit) }
    }
}

impl KitConfig {
    /// The kit for an episode (`None` = plain start).
    pub fn kit_for(&self, seed: &str, deck_idx: u8) -> Option<StartKit> {
        match self {
            KitConfig::Explicit(k) => (!k.is_empty()).then(|| k.clone()),
            KitConfig::Sampler(s) => s.kit_for(seed, deck_idx),
        }
    }
}

fn weights(name: &str, w: &[f64], max_len: usize) -> Result<Vec<f64>, String> {
    if w.is_empty() || w.len() > max_len + 1 {
        return Err(format!("start_kit.{name}: 1..={} weights (index = count)", max_len + 1));
    }
    if w.iter().any(|x| !(*x >= 0.0)) || w.iter().sum::<f64>() <= 0.0 {
        return Err(format!("start_kit.{name}: weights must be >= 0 and not all zero"));
    }
    Ok(w.to_vec())
}

/// Validate a sampler (the pyo3 layer fills it from the dict).
pub fn make_sampler(
    prob: f64,
    n_jokers: Option<Vec<f64>>,
    n_vouchers: Option<Vec<f64>>,
    n_consumables: Option<Vec<f64>>,
    dollars_max: i64,
    ante_shift_vouchers: bool,
) -> Result<KitSampler, String> {
    if !(prob >= 0.0) {
        return Err("start_kit.prob must be >= 0".into());
    }
    if !(0..=1000).contains(&dollars_max) {
        return Err("start_kit.dollars_max must be in 0..=1000".into());
    }
    Ok(KitSampler {
        prob,
        n_jokers: weights("n_jokers", &n_jokers.unwrap_or_else(|| vec![1.0]), MAX_JOKERS)?,
        n_vouchers: weights("n_vouchers", &n_vouchers.unwrap_or_else(|| vec![1.0]), 4)?,
        n_consumables: weights("n_consumables", &n_consumables.unwrap_or_else(|| vec![1.0]), MAX_CONS)?,
        dollars_max: dollars_max as u32,
        ante_shift_vouchers,
    })
}

/// Parse and validate one explicit joker entry.
pub fn make_kit_joker(id: &str, edition: Option<&str>, eternal: bool) -> Result<KitJoker, String> {
    let edition = match edition {
        None => None,
        Some(e) => Some(parse_edition(e).ok_or_else(|| {
            format!("start_kit: unknown edition {e:?} (foil / holo / polychrome / negative)")
        })?),
    };
    Ok(KitJoker { key: id.to_string(), edition, eternal, pinned: false })
}

/// Explicit-kit validation including the size caps the observation can show.
pub fn validate_explicit(kit: &StartKit) -> Result<(), String> {
    kit.validate()?;
    if kit.jokers.len() > MAX_JOKERS {
        return Err(format!("start_kit: at most {MAX_JOKERS} jokers (the observation shows {MAX_JOKERS})"));
    }
    if kit.consumables.len() > MAX_CONS {
        return Err(format!("start_kit: at most {MAX_CONS} consumables (the observation shows {MAX_CONS})"));
    }
    Ok(())
}
