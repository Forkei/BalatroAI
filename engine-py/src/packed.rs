//! Packed batch layout: one contiguous row per env for every output family.
//!
//! The lean array API (`BalatroVecEnv.step_arrays` / `reset_arrays`) writes the
//! observation and masks of env `i` straight into row `i` of four persistent
//! buffers (no per-env allocation, no stacking copy):
//!
//! | buffer   | dtype | shape         | content                                  |
//! |----------|-------|---------------|------------------------------------------|
//! | `obs_f`  | f32   | `[N, OBS_F]`  | the 19 float obs arrays (10 v3 + 6 v4 + 2 + 1 revision 5), [`OBS_F_FIELDS`] |
//! | `obs_i`  | i64   | `[N, OBS_I]`  | the 6 id arrays, [`OBS_I_FIELDS`]         |
//! | `mask_b` | u8    | `[N, MASK_B]` | the 12 bool masks (0/1), [`MASK_B_FIELDS`] |
//! | `mask_i` | i32   | `[N, MASK_I]` | `select_bounds`, `use_target_bounds`(+x5) |
//!
//! Field order and offsets are defined ONCE here (const-evaluated) and exported
//! to Python through `env_spec()["PACKED"]`; Python never hardcodes offsets.

use crate::spec::*;

#[derive(Clone, Copy, Debug)]
pub struct FieldSpec {
    /// Key the policy consumes (`obs` / `masks` dict key).
    pub name: &'static str,
    /// Per-env shape of the field once unpacked.
    pub shape: &'static [usize],
    /// Offset (in elements) of the field inside one packed row.
    pub offset: usize,
    /// Element count (`product(shape)`).
    pub len: usize,
}

const fn prod(s: &[usize]) -> usize {
    let mut p = 1;
    let mut i = 0;
    while i < s.len() {
        p *= s[i];
        i += 1;
    }
    p
}

const fn build<const N: usize>(defs: [(&'static str, &'static [usize]); N]) -> [FieldSpec; N] {
    let mut out = [FieldSpec {
        name: "",
        shape: &[],
        offset: 0,
        len: 0,
    }; N];
    let mut off = 0;
    let mut i = 0;
    while i < N {
        let len = prod(defs[i].1);
        out[i] = FieldSpec {
            name: defs[i].0,
            shape: defs[i].1,
            offset: off,
            len,
        };
        off += len;
        i += 1;
    }
    out
}

const fn total<const N: usize>(f: &[FieldSpec; N]) -> usize {
    f[N - 1].offset + f[N - 1].len
}

/// Float observation arrays (f32), in packed order.
pub const OBS_F_FIELDS: [FieldSpec; 20] = build([
    ("hand", &[MAX_HAND, F_CARD]),
    ("jokers", &[MAX_JOKERS, F_JOKER]),
    ("consumables", &[MAX_CONS, F_CONS]),
    ("shop", &[N_SHOP, F_SHOP]),
    ("pack", &[MAX_PACK, F_CARD]),
    ("pack_effect", &[MAX_PACK, F_CE]),
    ("deck_remaining", &[DECK_REMAINING]),
    ("deck_aux", &[DECK_AUX]),
    ("deck_mods", &[MAX_DECK_MODS, F_CARD]),
    ("global", &[GLOBAL_LEN]),
    // ---- obs v4 (appended; all zero with obs_version 3) ----
    ("sub_play", &[N_SUB, F_SUB_PLAY]),
    ("g_pv", &[G_PV_LEN]),
    ("shop_x", &[N_SHOP, F_SHOP_X]),
    ("pack_x", &[MAX_PACK, F_SHOP_X]),
    ("jokers_x", &[MAX_JOKERS, F_JOKER_X]),
    ("g_x", &[G_X_LEN]),
    // ---- env revision 5 (appended; all zero below obs_version 5) ----
    ("g_r5", &[G_R5_LEN]),
    ("tok_r5", &[R5T_ROWS, F_CARD]),
    // ---- env revision 5, reach and capacity (rows past the v3 / v4 capacities; zero below revision 5) ----
    ("x5", &[X5_LEN]),
    // ---- build goals (docs/BUILD_GOALS.md; all zero without a goal) ----
    ("g_build", &[G_BUILD_LEN]),
]);
pub const OBS_F: usize = total(&OBS_F_FIELDS);
/// Width of the v3 part of a packed float row (the v4 fields start here).
pub const OBS_F_V3: usize = OBS_F_FIELDS[9].offset + OBS_F_FIELDS[9].len;

/// Id observation arrays (i64), in packed order.
pub const OBS_I_FIELDS: [FieldSpec; 6] = build([
    ("jokers_id", &[MAX_JOKERS]),
    ("consumables_id", &[MAX_CONS]),
    ("shop_id", &[N_SHOP]),
    ("pack_id", &[MAX_PACK]),
    ("global_ids", &[GLOBAL_IDS_LEN]),
    ("x5_id", &[X5_ID_LEN]),
]);
pub const OBS_I: usize = total(&OBS_I_FIELDS);

/// Boolean mask arrays (u8 0/1), in packed order.
pub const MASK_B_FIELDS: [FieldSpec; 13] = build([
    ("action_type_mask", &[N_ACTION_TYPES]),
    ("card_mask", &[MAX_HAND]),
    ("card_forced_mask", &[MAX_HAND]),
    ("joker_mask", &[MAX_JOKERS]),
    ("joker_move_mask", &[MAX_JOKERS]),
    ("consumable_sell_mask", &[MAX_CONS]),
    ("consumable_use_mask", &[MAX_CONS]),
    ("shop_mask", &[N_SHOP]),
    ("shop_buy_and_use_mask", &[N_SHOP]),
    ("pack_open_mask", &[N_PACKS]),
    ("pack_mask", &[MAX_PACK]),
    ("mask_x5", &[MASK_X5_LEN]),
    // build goals: per window subset, may it be played (all 1 without a goal)
    ("play_sub_mask", &[N_SUB]),
]);
pub const MASK_B: usize = total(&MASK_B_FIELDS);

/// Integer mask bounds (i32), in packed order.
pub const MASK_I_FIELDS: [FieldSpec; 3] = build([
    ("select_bounds", &[2, 2]),
    ("use_target_bounds", &[MAX_CONS, 2]),
    ("use_target_bounds_x5", &[CONS_X5, 2]),
]);
pub const MASK_I: usize = total(&MASK_I_FIELDS);

/// Max hand-target entries per action (`a_tgt` width).
pub const MAX_TGT: usize = 3;

/// One output vector per env (name, numpy dtype string).
pub const PER_ENV_OUTPUTS: [(&str, &str); 20] = [
    ("reward", "float32"),
    ("terminated", "uint8"),
    ("truncated", "uint8"),
    ("blind_cleared", "uint8"),
    ("fallback", "uint8"),
    ("final_ante", "int32"),
    ("final_won", "uint8"),
    ("final_rung", "int32"),
    // goal horizon: the finished episode's goal ante and whether its boss fell
    ("final_goal", "int32"),
    ("final_goal_reached", "uint8"),
    // wall starts (docs/WALL_STARTS.md): the ante the finished episode was restored at
    // (0 = a full game; always 0 without the `wall_starts` key) and its stake
    ("final_restart", "int32"),
    ("final_stake", "int32"),
    // build goals (docs/BUILD_GOALS.md; all 0 without the keys): the finished episode's goal at its
    // start and at its end (codes, 0 = none), how often it changed, its plays and the plays of the
    // goal active when they were made; `build_point` = the lane now stands at the first Blind
    // Select of an ante (where `evalkit --build-goal auto` chooses); `final_build_plain` = a plain
    // game (start none, no redraw to a goal up to the goal ante; decided from the seed at reset)
    ("final_build", "int32"),
    ("final_build_end", "int32"),
    ("final_build_switches", "int32"),
    ("final_plays", "int32"),
    ("final_build_plays", "int32"),
    ("build_point", "uint8"),
    ("final_build_plain", "int32"),
    // challenge episodes (the development log 29.26): the finished episode's challenge, an index into
    // `env_spec()["CHALLENGE_IDS"]`, -1 = a plain episode
    ("final_challenge", "int32"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_totals() {
        // 416+160+36+126+130+30+52+19+1040+359 (v3) + 637*12+24+36+20+80+40 (v4)
        assert_eq!(OBS_F_V3, 2368);
        assert_eq!(N_SUB, 637);
        // + revision 5: g_r5 (135) and tok_r5 ((9 + 72) rows x 26)
        assert_eq!(
            OBS_F,
            2368 + 637 * 12 + 24 + 36 + 20 + 80 + 40 + G_R5_LEN + R5T_ROWS * F_CARD + X5_LEN + G_BUILD_LEN
        );
        assert_eq!(G_BUILD_LEN, 12);
        // + env revision 5, reach and capacity: x5 = 16 hand rows x 26, 14 joker rows x (16 + 8),
        // 12 consumable rows x 9, 6 voucher rows x 14, 8 global columns
        assert_eq!(X5_LEN, 16 * 26 + 14 * 16 + 14 * 8 + 12 * 9 + 6 * 14 + 8);
        assert_eq!(X5_ID_LEN, 14 + 12 + 6);
        assert_eq!(MASK_X5_LEN, 16 + 16 + 14 + 14 + 12 + 12 + 6);
        assert_eq!(G_R5_LEN, 135);
        assert_eq!(R5T_ROWS, 81);
        assert_eq!(OBS_I, 10 + 4 + 9 + 5 + 4 + X5_ID_LEN);
        assert_eq!(MASK_B, 19 + 16 + 16 + 10 + 10 + 4 + 4 + 9 + 9 + 2 + 5 + MASK_X5_LEN + N_SUB);
        assert_eq!(MASK_I, 12 + 2 * CONS_X5);
        for f in OBS_F_FIELDS.iter().chain(&OBS_I_FIELDS).chain(&MASK_B_FIELDS).chain(&MASK_I_FIELDS) {
            assert_eq!(prod(f.shape), f.len, "{}", f.name);
        }
    }
}
