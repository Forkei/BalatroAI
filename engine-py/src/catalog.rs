//! Catalog IDs: stable integer identity ids for every center key,
//! derived from content.rs array order (the arrays are sorted by the
//! game's `order` field, so index-in-array is a stable, meaningful id).
//!
//! Id 0 is reserved for "none / padding". Ids are then assigned in block
//! order: c_base, JOKERS, TAROTS, PLANETS, SPECTRALS, VOUCHERS, BOOSTERS,
//! ENHANCEMENTS. Blinds and tags have their own small id spaces (index
//! into BLINDS / TAGS, 1-based with 0 = none).

use balatro_engine::content;
use balatro_engine::item_gen::BOOSTERS;
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct Catalog {
    /// keys[id] == center key; keys[0] == "" (padding).
    pub keys: Vec<&'static str>,
    /// Human-readable names, same indexing.
    pub names: Vec<&'static str>,
    index: HashMap<&'static str, i64>,
}

impl Catalog {
    pub fn id(&self, key: &str) -> i64 {
        *self.index.get(key).unwrap_or(&0)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }
}

pub fn catalog() -> &'static Catalog {
    static CAT: OnceLock<Catalog> = OnceLock::new();
    CAT.get_or_init(|| {
        let mut keys: Vec<&'static str> = vec![""];
        let mut names: Vec<&'static str> = vec![""];
        // Base playing card center (shop playing-card stock).
        keys.push("c_base");
        names.push("Base Card");
        for set in [
            content::JOKERS,
            content::TAROTS,
            content::PLANETS,
            content::SPECTRALS,
            content::VOUCHERS,
        ] {
            for c in set {
                keys.push(c.key);
                names.push(c.name);
            }
        }
        for b in BOOSTERS {
            keys.push(b.key);
            names.push(b.name);
        }
        for c in content::ENHANCEMENTS {
            keys.push(c.key);
            names.push(c.name);
        }
        let index = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as i64))
            .collect();
        Catalog { keys, names, index }
    })
}

/// 1-based id into BLINDS (0 = none).
pub fn blind_id(key: &str) -> i64 {
    content::BLINDS
        .iter()
        .position(|b| b.key == key)
        .map(|i| i as i64 + 1)
        .unwrap_or(0)
}

/// 1-based id into VOUCHERS (0 = none).
pub fn voucher_index(key: &str) -> Option<usize> {
    content::VOUCHERS.iter().position(|v| v.key == key)
}

/// Index into TAGS (None for unknown).
pub fn tag_index(key: &str) -> Option<usize> {
    content::TAGS.iter().position(|t| t.key == key)
}

/// Rarity of a center key (jokers 1..4; 0 otherwise).
pub fn rarity(key: &str) -> i32 {
    content::JOKERS
        .iter()
        .find(|j| j.key == key)
        .map(|j| j.rarity)
        .unwrap_or(0)
}

/// Joker keys the base ("fresh") profile leaves locked: content.rs JOKERS
/// with `unlocked == false`, in array (`order`) order. `unlock_mode` injects
/// a subset of these via `Game::new_run_unlocked`, and the global-vector
/// availability bitmask (spec::G_UNLOCK_MASK) reports the same subset in this
/// order. NOTE: 5 of the 45 are Legendary (rarity 4) and pass the pool
/// `unlocked ~= false` gate regardless (item_gen::cull_center), so injecting
/// them is a harmless no-op — but keeping them in the set holds the bitmask
/// aligned to the JOKERS-locked block and the "45 unlockables" framing.
pub fn unlockable_joker_keys() -> &'static [&'static str] {
    static KEYS: OnceLock<Vec<&'static str>> = OnceLock::new();
    KEYS.get_or_init(|| {
        content::JOKERS
            .iter()
            .filter(|j| !j.unlocked)
            .map(|j| j.key)
            .collect()
    })
}

/// Voucher keys the base ("fresh") profile leaves locked: content.rs VOUCHERS
/// with `unlocked == false` (the 16 tier-2 vouchers), in array (`order`)
/// order. Env revision 5 draws a subset of them per episode
/// (`select_unlock_groups`), reports it in `g_r5[R5_VOUCHER_UNLOCK..]` in this
/// order, and passes it to the engine as `unlocked_extra` (a tier-2 voucher
/// still needs its tier-1 voucher redeemed in the run, `VOUCHER_REQUIRES`).
pub fn unlockable_voucher_keys() -> &'static [&'static str] {
    static KEYS: OnceLock<Vec<&'static str>> = OnceLock::new();
    KEYS.get_or_init(|| {
        content::VOUCHERS
            .iter()
            .filter(|v| !v.unlocked)
            .map(|v| v.key)
            .collect()
    })
}

/// Centers whose *discovered* flag gates a skip tag in the tag pool
/// (`item_gen::TAG_REQUIRES`: Rare needs j_blueprint, Negative e_negative,
/// Foil e_foil, Holographic e_holo, Polychrome e_polychrome), in that order.
/// A veteran profile has discovered all of them; a fresh one none.
pub fn discoverable_tag_centers() -> Vec<&'static str> {
    balatro_engine::item_gen::TAG_REQUIRES
        .iter()
        .map(|(_, center)| *center)
        .collect()
}

pub fn blind_keys() -> Vec<&'static str> {
    content::BLINDS.iter().map(|b| b.key).collect()
}

pub fn tag_keys() -> Vec<&'static str> {
    content::TAGS.iter().map(|t| t.key).collect()
}
