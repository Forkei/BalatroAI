//! `balatro_env` — PyO3 bindings over balatro-engine (docs/ENV_SPEC.md).
//!
//! Python surface:
//! - `BalatroEnv(config=None)`: `reset(seed)`, `step(action_dict)`,
//!   `legal_actions()`, `clone_state()` / `restore_state()`, `masks()`.
//! - `BalatroVecEnv(n, config=None)`: batched reset/step, auto-reset.
//! - id<->key tables: `catalog_keys()`, `catalog_names()`, `blind_keys()`,
//!   `tag_keys()`, and `spec()` (layout constants).

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod build;
pub mod catalog;
pub mod core;
pub mod descriptors;
pub mod expert_py;
pub mod kit;
pub mod obs_r5;
pub mod obs_v4;
pub mod packed;
pub mod spec;
pub mod subsets;
pub mod vecenv;
pub mod wallstart;
pub mod whatif;

use crate::core::{Action, EnvConfig, EnvCore, Masks, Obs, StepOut, UnlockMode};
use crate::packed::MAX_TGT;
use crate::vecenv::{
    step_slot, validate_actions, ActionError, ActionsIn, OutPtrs, Rung, RungKind, StepError,
    StepRes, VecCore,
};
use numpy::{
    IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray,
    PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

create_exception!(
    balatro_env,
    IllegalActionError,
    PyValueError,
    "The action was illegal — the exported mask should have prevented it."
);

// ---------------------------------------------------------------------------
// Config / action decoding
// ---------------------------------------------------------------------------

/// A goal ante: an integer >= 1 (no upper bound; the engine is defined to ante 39+).
fn check_goal(g: i64) -> PyResult<i32> {
    if !(1..=i32::MAX as i64).contains(&g) {
        return Err(PyValueError::new_err(
            "goal ante must be an integer >= 1 (8 = clear the ante-8 boss, the plain win)",
        ));
    }
    Ok(g as i32)
}

/// A challenge named by id (`c_omelette_1`), by id without the `c_` prefix (`omelette_1`), by its
/// name (`Rich get Richer`, case-insensitive) or by index (0..20, the order of `G.CHALLENGES`).
fn challenge_index_of(v: &Bound<'_, PyAny>) -> PyResult<u8> {
    use balatro_engine::challenge::CHALLENGES;
    if let Ok(i) = v.extract::<i64>() {
        if (0..CHALLENGES.len() as i64).contains(&i) {
            return Ok(i as u8);
        }
        return Err(PyValueError::new_err(format!("challenge index {i} is not in 0..{}", CHALLENGES.len())));
    }
    let s: String = v.extract()?;
    challenge_index_of_str(&s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown challenge {s:?} (an id like 'c_omelette_1', a name, or an index 0..{}; see env_spec()['CHALLENGE_IDS'])",
            CHALLENGES.len()
        ))
    })
}

fn challenge_index_of_str(s: &str) -> Option<u8> {
    use balatro_engine::challenge::CHALLENGES;
    let t = s.trim();
    if let Ok(i) = t.parse::<usize>() {
        return (i < CHALLENGES.len()).then_some(i as u8);
    }
    let low = t.to_lowercase();
    CHALLENGES
        .iter()
        .position(|c| {
            c.id == low || c.id.strip_prefix("c_") == Some(low.as_str()) || c.name.to_lowercase() == low
        })
        .map(|i| i as u8)
}

/// `challenge_mix`: a dict {challenge: weight} (id, name or index keys; the key "plain" / "none" is
/// the share of plain games) or a list of 20 (challenges) or 21 (plus plain games) weights.
fn parse_challenge_mix(v: &Bound<'_, PyAny>) -> PyResult<Option<[f64; crate::core::N_CHALLENGES + 1]>> {
    const N: usize = crate::core::N_CHALLENGES;
    let mut a = [0.0f64; N + 1];
    if let Ok(d) = v.downcast::<PyDict>() {
        if d.is_empty() {
            return Ok(None);
        }
        for (k, x) in d.iter() {
            let w: f64 = x.extract()?;
            if !(w >= 0.0) || !w.is_finite() {
                return Err(PyValueError::new_err("challenge_mix weights must be finite and >= 0"));
            }
            let i = match k.extract::<String>() {
                Ok(s) if matches!(s.to_lowercase().as_str(), "plain" | "none") => N,
                _ => challenge_index_of(&k)? as usize,
            };
            a[i] += w;
        }
    } else {
        let w: Vec<f64> = v
            .extract()
            .map_err(|_| PyValueError::new_err("challenge_mix must be a dict {challenge: weight} or a list of weights"))?;
        if w.is_empty() {
            return Ok(None);
        }
        if (w.len() != N && w.len() != N + 1) || w.iter().any(|x| !(*x >= 0.0) || !x.is_finite()) {
            return Err(PyValueError::new_err(
                "challenge_mix as a list needs 20 (challenges) or 21 (plus plain games) finite weights >= 0",
            ));
        }
        a[..w.len()].copy_from_slice(&w);
    }
    if a.iter().sum::<f64>() <= 0.0 {
        return Err(PyValueError::new_err("challenge_mix weights are all zero"));
    }
    Ok(Some(a))
}

/// `goal_ante_mix`: a dict {ante: weight} (int or numeric-string keys) or a list
/// of [ante, weight] pairs -> `(ante, weight)` sorted by ante, an ante given twice
/// summed; `None` for an empty mix.
fn parse_goal_mix(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<(i32, f64)>>> {
    let bad = || {
        PyValueError::new_err(
            "goal_ante_mix must be {ante: weight} or [[ante, weight], ...] with integer ante >= 1 \
             and non-negative weights, not all zero",
        )
    };
    let mut raw: Vec<(i64, f64)> = Vec::new();
    if let Ok(d) = v.downcast::<PyDict>() {
        for (k, x) in d.iter() {
            let a: i64 = match k.extract::<i64>() {
                Ok(a) => a,
                Err(_) => k.extract::<String>()?.trim().parse::<i64>().map_err(|_| bad())?,
            };
            raw.push((a, x.extract::<f64>()?));
        }
    } else {
        for item in v.try_iter()? {
            // a pair as a list or a tuple
            let pair: Vec<Bound<'_, PyAny>> =
                item?.try_iter().map_err(|_| bad())?.collect::<PyResult<_>>()?;
            if pair.len() != 2 {
                return Err(bad());
            }
            let a: i64 = pair[0].extract().map_err(|_| bad())?;
            let w: f64 = pair[1].extract().map_err(|_| bad())?;
            raw.push((a, w));
        }
    }
    if raw.is_empty() {
        return Ok(None);
    }
    let mut mix: Vec<(i32, f64)> = Vec::new();
    for (a, w) in raw {
        let a = check_goal(a)?;
        if !(w >= 0.0) || !w.is_finite() {
            return Err(bad());
        }
        match mix.iter_mut().find(|m| m.0 == a) {
            Some(m) => m.1 += w,
            None => mix.push((a, w)),
        }
    }
    mix.sort_by_key(|m| m.0);
    if mix.iter().map(|m| m.1).sum::<f64>() <= 0.0 {
        return Err(bad());
    }
    Ok(Some(mix))
}

/// `reward_type_play`: {hand type name: bonus} (names as the build goals: `flush`, `straight_flush`,
/// `two_pair` ..., case-insensitive, spaces / dashes read as underscores). None / `{}` = off (the
/// reward is byte-identical to a config without the key); a non-empty map, even of zeros, switches
/// the per-type play counters on. Refused: `none` or an unknown name, a bonus that is not finite, a
/// type twice (after normalising the name).
fn parse_type_play(v: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 12]>> {
    if v.is_none() {
        return Ok(None);
    }
    let bad = |m: String| PyValueError::new_err(format!("reward_type_play: {m}"));
    let d = v
        .downcast::<PyDict>()
        .map_err(|_| bad("expected a map {hand type name: bonus}".into()))?;
    if d.is_empty() {
        return Ok(None);
    }
    let mut out = [0.0f64; 12];
    let mut seen = [false; 12];
    for (k, x) in d.iter() {
        let name: String = k.extract().map_err(|_| bad("keys are hand type names".into()))?;
        let code = crate::build::build_code(&name)
            .filter(|&c| c >= 1)
            .ok_or_else(|| bad(format!("unknown hand type {name:?} (known: {})", crate::build::BUILD_NAMES[1..].join(", "))))?;
        let bonus: f64 = x.extract().map_err(|_| bad(format!("the bonus of {name:?} is not a number")))?;
        if !bonus.is_finite() {
            return Err(bad(format!("the bonus of {name:?} is not finite")));
        }
        let t = code as usize - 1;
        if seen[t] {
            return Err(bad(format!("{name:?} given twice")));
        }
        seen[t] = true;
        out[t] = bonus;
    }
    Ok(Some(out))
}

fn parse_config(d: Option<&Bound<'_, PyDict>>) -> PyResult<EnvConfig> {
    let mut cfg = EnvConfig::default();
    let Some(d) = d else { return Ok(cfg) };
    // v4 behaviour keys: unset -> the per-version default (resolved below).
    let mut mask_skips: Option<bool> = None;
    let mut move_budget: Option<i32> = None;
    // Card-arrangement keys: unset -> on at revision 5, off below (resolved below).
    let mut card_order: Option<bool> = None;
    let mut ordered_tg: Option<bool> = None;
    // Build goals (crate::build): resolved after the loop.
    let mut build_fixed: Option<u8> = None;
    let mut build_mix: Option<Vec<(u8, f64)>> = None;
    let mut build_switch: Option<f64> = None;
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "endless" => cfg.endless = v.extract()?,
            "max_steps" => cfg.max_steps = v.extract()?,
            "reward_blind_base" => cfg.reward.blind_base = v.extract()?,
            "reward_boss_extra" => cfg.reward.boss_extra = v.extract()?,
            "reward_win_bonus" => cfg.reward.win_bonus = v.extract()?,
            "reward_loss_frac_scale" => cfg.reward.loss_frac_scale = v.extract()?,
            "reward_post_goal_ante" => cfg.reward.post_goal_ante = v.extract()?,
            "reward_margin_coef" => cfg.reward.margin_coef = v.extract()?,
            "reward_margin_decades" => cfg.reward.margin_decades = v.extract()?,
            "reward_type_play" => cfg.reward.type_play = parse_type_play(&v)?,
            "score_coef" => cfg.reward.score_coef = v.extract()?,
            "money_coef" => cfg.reward.money_coef = v.extract()?,
            "deck_quality_coef" => cfg.reward.deck_quality_coef = v.extract()?,
            "step_penalty" => cfg.reward.step_penalty = v.extract()?,
            "stake" => {
                let s: i64 = v.extract()?;
                if !(1..=8).contains(&s) {
                    return Err(PyValueError::new_err(
                        "stake must be an integer in 1..=8 (White=1 … Gold=8)",
                    ));
                }
                cfg.stake = s as u8;
            }
            "deck" => {
                // Accept either the content key ("b_red") or the bare colour
                // ("red"). Maps to an index into content::BACKS (0..=14).
                let s: String = v.extract()?;
                let key = if s.starts_with("b_") {
                    s.to_lowercase()
                } else {
                    format!("b_{}", s.to_lowercase())
                };
                // Only decks with certified LuaJIT parity are accepted. All
                // 15 Backs are now implemented + certified against the headless
                // oracle: Tier-1 scalar decks, Tier-2 starting-inventory decks
                // (Magic/Nebula/Ghost/Zodiac: vouchers + consumables + spectral
                // rate), and Tier-3 RNG/run-dynamic decks (Erratic deck-build
                // stream, Anaglyph boss-defeat Double Tag, Plasma score
                // balancing).
                const CERTIFIED: &[&str] = &[
                    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_painted",
                    "b_plasma", "b_abandoned", "b_checkered", "b_magic", "b_nebula",
                    "b_ghost", "b_zodiac", "b_anaglyph", "b_erratic",
                ];
                match balatro_engine::content::BACKS
                    .iter()
                    .position(|b| b.key == key)
                {
                    Some(i) if i < 15 && CERTIFIED.contains(&key.as_str()) => {
                        cfg.deck = i as u8
                    }
                    Some(_) => {
                        return Err(PyValueError::new_err(format!(
                            "deck {s:?} is a known Back but not yet certified in the \
                             engine (implemented + certified: red, blue, yellow, green, \
                             black, painted, plasma, abandoned, checkered, magic, nebula, \
                             ghost, zodiac, anaglyph, erratic)"
                        )))
                    }
                    None => {
                        return Err(PyValueError::new_err(format!(
                            "unknown deck {s:?} (expected a Back key b_red..b_erratic \
                             or the bare colour, e.g. 'blue')"
                        )))
                    }
                }
            }
            "stake_mix" => {
                // Relative weights of stakes 1..=8; None / [] = fixed `stake`.
                if v.is_none() {
                    cfg.stake_mix = None;
                } else {
                    let w: Vec<f64> = v.extract()?;
                    if w.is_empty() {
                        cfg.stake_mix = None;
                    } else {
                        if w.len() != 8 || w.iter().any(|x| !(*x >= 0.0)) || w.iter().sum::<f64>() <= 0.0 {
                            return Err(PyValueError::new_err(
                                "stake_mix must be 8 non-negative weights (stakes 1..8), not all zero",
                            ));
                        }
                        let mut a = [0.0; 8];
                        a.copy_from_slice(&w);
                        cfg.stake_mix = Some(a);
                    }
                }
            }
            "goal_ante" => {
                // Goal horizon: the ante whose boss ends the episode (>= 1);
                // None = the game's own horizon (8).
                if v.is_none() {
                    cfg.goal_ante = None;
                } else {
                    let g: i64 = v.extract()?;
                    cfg.goal_ante = Some(check_goal(g)?);
                }
            }
            "goal_ante_mix" => {
                // {ante: weight} (JSON string keys accepted) or [[ante, weight], ...];
                // None / {} / [] = fixed `goal_ante`.
                if v.is_none() {
                    cfg.goal_mix = None;
                } else {
                    cfg.goal_mix = parse_goal_mix(&v)?;
                }
            }
            "deck_mix" => {
                // {deck name: weight}, names as for `deck`; None / {} = fixed `deck`.
                if v.is_none() {
                    cfg.deck_mix = None;
                } else {
                    let w: std::collections::HashMap<String, f64> = v.extract()?;
                    if w.is_empty() {
                        cfg.deck_mix = None;
                    } else {
                        let mut a = [0.0; 15];
                        for (name, x) in &w {
                            let key = if name.starts_with("b_") {
                                name.to_lowercase()
                            } else {
                                format!("b_{}", name.to_lowercase())
                            };
                            let i = balatro_engine::content::BACKS
                                .iter()
                                .position(|b| b.key == key)
                                .filter(|i| *i < 15)
                                .ok_or_else(|| PyValueError::new_err(format!("deck_mix: unknown deck {name:?}")))?;
                            if !(*x >= 0.0) {
                                return Err(PyValueError::new_err("deck_mix weights must be >= 0"));
                            }
                            a[i] = *x;
                        }
                        if a.iter().sum::<f64>() <= 0.0 {
                            return Err(PyValueError::new_err("deck_mix weights are all zero"));
                        }
                        cfg.deck_mix = Some(a);
                    }
                }
            }
            "start_kit" => cfg.start_kit = parse_start_kit(&v)?,
            "challenge" => {
                // One challenge for every episode (id, name or index); None = no challenge.
                cfg.challenge = if v.is_none() { None } else { Some(challenge_index_of(&v)?) };
            }
            "challenge_mix" => {
                cfg.challenge_mix = if v.is_none() { None } else { parse_challenge_mix(&v)? };
            }
            "unlock_mode" => {
                let s: String = v.extract()?;
                cfg.unlock_mode = match s.to_lowercase().as_str() {
                    "fresh" => UnlockMode::Fresh,
                    "full" => UnlockMode::Full,
                    "random" => UnlockMode::Random,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unlock_mode must be 'fresh', 'full' or 'random', got {other:?}"
                        )))
                    }
                };
            }
            "unlock_p_fresh" => cfg.unlock_p_fresh = v.extract()?,
            "unlock_p_full" => cfg.unlock_p_full = v.extract()?,
            "force_boss" => cfg.force_boss = Some(v.extract()?),
            "obs_version" => {
                let n: i64 = v.extract()?;
                if !(3..=5).contains(&n) {
                    return Err(PyValueError::new_err(
                        "obs_version must be 3 (legacy, bit-identical), 4 or 5",
                    ));
                }
                cfg.obs_version = n as u8;
            }
            "mask_unmodeled_skips" => mask_skips = Some(v.extract()?),
            "move_budget" => move_budget = Some(v.extract()?),
            "preview" => cfg.preview = v.extract()?,
            "precise_facedown" => cfg.precise_facedown = v.extract()?,
            "auto_order" => cfg.auto_order = v.extract()?,
            "auto_card_order" => card_order = Some(v.extract()?),
            "ordered_targets" => ordered_tg = Some(v.extract()?),
            "tactician" => {
                let s: String = v.extract()?;
                cfg.tactician = match s.to_lowercase().as_str() {
                    "none" | "" => None,
                    "heuristic" => Some(balatro_engine::tactics::TacticianKind::Heuristic),
                    "maxplay" => Some(balatro_engine::tactics::TacticianKind::MaxPlay),
                    "lookahead" => Some(balatro_engine::tactics::TacticianKind::Lookahead1),
                    "rollout" => Some(balatro_engine::tactics::TacticianKind::Rollout),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "tactician must be 'none', 'maxplay', 'lookahead', 'rollout' (or 'heuristic', the diagnostic base policy), got {other:?}"
                        )))
                    }
                };
            }
            "tactician_k" => {
                let k: i64 = v.extract()?;
                if !(1..=4096).contains(&k) {
                    return Err(PyValueError::new_err("tactician_k must be in 1..=4096"));
                }
                cfg.tactician_k = k as usize;
            }
            "tactician_scope" => {
                let s: String = v.extract()?;
                cfg.tactician_scope = match s.to_lowercase().as_str() {
                    "plays" => balatro_engine::tactics::Scope::Plays,
                    "hand" => balatro_engine::tactics::Scope::Hand,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "tactician_scope must be 'plays' or 'hand', got {other:?}"
                        )))
                    }
                };
            }
            "tactician_shadow" => cfg.tactician_shadow = v.extract()?,
            "tactician_max_ante" => cfg.tactician_max_ante = v.extract()?,
            "wall_starts" => cfg.wall_starts = parse_wall_starts(&v)?,
            "build_goal" => {
                // one goal for every episode ("none" = the feature on, no goal)
                if !v.is_none() {
                    let s: String = v.extract()?;
                    build_fixed = Some(build_code_or_err(&s)?);
                }
            }
            "build_goal_mix" => {
                if !v.is_none() {
                    build_mix = parse_build_mix(&v)?;
                }
            }
            "build_goal_switch" => {
                if !v.is_none() {
                    build_switch = Some(v.extract()?);
                }
            }
            other => {
                return Err(PyKeyError::new_err(format!(
                    "unknown config key {other:?}"
                )))
            }
        }
    }
    if cfg.challenge.is_some() && cfg.challenge_mix.is_some() {
        return Err(PyValueError::new_err(
            "challenge and challenge_mix exclude each other: give one challenge or a mix",
        ));
    }
    if cfg.unlock_p_fresh < 0.0
        || cfg.unlock_p_full < 0.0
        || cfg.unlock_p_fresh + cfg.unlock_p_full > 1.0
    {
        return Err(PyValueError::new_err(
            "unlock_p_fresh/unlock_p_full must be >= 0 and sum to <= 1",
        ));
    }
    // Per-version defaults for the behaviour keys (explicit values win in
    // either version): v4 masks unmodeled skips and budgets joker moves.
    let v4 = cfg.is_v4();
    cfg.mask_unmodeled_skips = mask_skips.unwrap_or(v4);
    cfg.move_budget = move_budget.unwrap_or(if v4 { 3 } else { -1 });
    // Revision 5 = all three handicap packages: the engine seats the best card order and
    // honours the click order of Death's targets unless a key says otherwise.
    cfg.auto_card_order = card_order.unwrap_or(cfg.is_v5());
    cfg.ordered_targets = ordered_tg.unwrap_or(cfg.is_v5());
    if build_fixed.is_some() && build_mix.is_some() {
        return Err(PyValueError::new_err(
            "build_goal and build_goal_mix exclude each other: give one goal or a mix",
        ));
    }
    if build_fixed.is_some() || build_mix.is_some() {
        let b = crate::build::BuildCfg {
            fixed: build_fixed.unwrap_or(0),
            mix: build_mix,
            switch: build_switch.unwrap_or(0.0),
        };
        b.validate().map_err(PyValueError::new_err)?;
        if cfg.tactician.is_some() {
            return Err(PyValueError::new_err(
                "a build goal cannot be combined with the in-round tactician (it would replace the goal's plays)",
            ));
        }
        cfg.build = Some(b);
    } else if build_switch.is_some_and(|p| p != 0.0) {
        return Err(PyValueError::new_err("build_goal_switch needs build_goal_mix"));
    }
    Ok(cfg)
}

/// A build-goal name ("none", "pair", "flush", ... any of `build::BUILD_NAMES`) -> its code.
fn build_code_or_err(s: &str) -> PyResult<u8> {
    crate::build::build_code(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown build goal {s:?} (known: {:?})",
            crate::build::BUILD_NAMES
        ))
    })
}

/// `build_goal_mix`: {name: weight} -> `(code, weight)` sorted by code; None for an empty mix.
fn parse_build_mix(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<(u8, f64)>>> {
    let d = v
        .downcast::<PyDict>()
        .map_err(|_| PyValueError::new_err("build_goal_mix must be a dict {goal name: weight}"))?;
    let mut mix: Vec<(u8, f64)> = Vec::new();
    for (k, x) in d.iter() {
        let name: String = k.extract()?;
        let c = build_code_or_err(&name)?;
        let w: f64 = x.extract()?;
        if !(w >= 0.0) || !w.is_finite() {
            return Err(PyValueError::new_err("build_goal_mix weights must be finite and >= 0"));
        }
        if mix.iter().any(|m| m.0 == c) {
            return Err(PyValueError::new_err(format!("build_goal_mix names {name:?} twice")));
        }
        mix.push((c, w));
    }
    if mix.is_empty() {
        return Ok(None);
    }
    mix.sort_by_key(|m| m.0);
    if mix.iter().map(|m| m.1).sum::<f64>() <= 0.0 {
        return Err(PyValueError::new_err("build_goal_mix weights are all zero"));
    }
    Ok(Some(mix))
}

/// The `wall_starts` config value (`crate::wallstart`): `None` / `{}` = off; a dict with any of
/// `prob`, `stakes`, `antes` ([lo, hi]), `take`, `cap`, `resample`, `seed` (defaults in
/// `WallCfg::default`).
fn parse_wall_starts(v: &Bound<'_, PyAny>) -> PyResult<Option<crate::wallstart::WallCfg>> {
    if v.is_none() {
        return Ok(None);
    }
    let d = v
        .downcast::<PyDict>()
        .map_err(|_| PyValueError::new_err("wall_starts must be a dict (or None)"))?;
    if d.is_empty() {
        return Ok(None);
    }
    const KEYS: [&str; 7] = ["prob", "stakes", "antes", "take", "cap", "resample", "seed"];
    for k in d.keys() {
        let ks: String = k.extract()?;
        if !KEYS.contains(&ks.as_str()) {
            return Err(PyKeyError::new_err(format!("unknown wall_starts key {ks:?} (known: {KEYS:?})")));
        }
    }
    let mut w = crate::wallstart::WallCfg::default();
    if let Some(x) = get_opt::<f64>(d, "prob")? {
        w.prob = x;
    }
    if let Some(x) = get_opt::<f64>(d, "take")? {
        w.take = x;
    }
    if let Some(x) = get_opt::<i64>(d, "cap")? {
        if x < 1 {
            return Err(PyValueError::new_err("wall_starts.cap must be >= 1"));
        }
        w.cap = x as usize;
    }
    if let Some(x) = get_opt::<bool>(d, "resample")? {
        w.resample = x;
    }
    if let Some(x) = get_opt::<u64>(d, "seed")? {
        w.seed = x;
    }
    if let Some(s) = get_opt::<Vec<i64>>(d, "stakes")? {
        if s.iter().any(|x| !(1..=8).contains(x)) {
            return Err(PyValueError::new_err("wall_starts.stakes must be stakes in 1..=8"));
        }
        w.stakes = s.into_iter().map(|x| x as u8).collect();
    }
    if let Some(a) = get_opt::<Vec<i64>>(d, "antes")? {
        if a.len() != 2 || a[0] < 1 || a[1] < a[0] || a[1] > i32::MAX as i64 {
            return Err(PyValueError::new_err("wall_starts.antes must be [lo, hi] with 1 <= lo <= hi"));
        }
        w.ante_lo = a[0] as i32;
        w.ante_hi = a[1] as i32;
    }
    w.validate().map_err(PyValueError::new_err)?;
    Ok(Some(w))
}

/// The `start_kit` config value: `None` / `{}` = plain starts; a dict with the
/// explicit keys (`jokers`, `vouchers`, `consumables`, `dollars`) = that kit in
/// every episode; a dict with the sampler keys (`prob`, `n_jokers`,
/// `n_vouchers`, `n_consumables`, `dollars_max`, `ante_shift_vouchers`) = a kit drawn per episode from
/// the seed (docs in `crate::kit`).
fn parse_start_kit(v: &Bound<'_, PyAny>) -> PyResult<Option<crate::kit::KitConfig>> {
    use crate::kit::{make_kit_joker, make_sampler, validate_explicit, KitConfig};
    if v.is_none() {
        return Ok(None);
    }
    let d = v
        .downcast::<PyDict>()
        .map_err(|_| PyValueError::new_err("start_kit must be a dict (or None)"))?;
    if d.is_empty() {
        return Ok(None);
    }
    const SAMPLER: [&str; 6] = [
        "prob",
        "n_jokers",
        "n_vouchers",
        "n_consumables",
        "dollars_max",
        "ante_shift_vouchers",
    ];
    const EXPLICIT: [&str; 4] = ["jokers", "vouchers", "consumables", "dollars"];
    let (mut sampler, mut explicit) = (false, false);
    for k in d.keys() {
        let ks: String = k.extract()?;
        if SAMPLER.contains(&ks.as_str()) {
            sampler = true;
        } else if EXPLICIT.contains(&ks.as_str()) {
            explicit = true;
        } else {
            return Err(PyKeyError::new_err(format!("unknown start_kit key {ks:?}")));
        }
    }
    if sampler && explicit {
        return Err(PyValueError::new_err(
            "start_kit mixes sampler keys (prob / n_* / dollars_max) with explicit keys \
             (jokers / vouchers / consumables / dollars)",
        ));
    }
    if sampler {
        let prob: f64 = get_opt(d, "prob")?.unwrap_or(1.0);
        let dollars_max: i64 = get_opt(d, "dollars_max")?.unwrap_or(0);
        let s = make_sampler(
            prob,
            get_opt(d, "n_jokers")?,
            get_opt(d, "n_vouchers")?,
            get_opt(d, "n_consumables")?,
            dollars_max,
            get_opt(d, "ante_shift_vouchers")?.unwrap_or(false),
        )
        .map_err(PyValueError::new_err)?;
        return Ok(Some(KitConfig::Sampler(s)));
    }
    let mut kit = balatro_engine::start_kit::StartKit::default();
    if let Some(list) = d.get_item("jokers")? {
        for item in list.try_iter()? {
            let item = item?;
            let kj = if let Ok(id) = item.extract::<String>() {
                make_kit_joker(&id, None, false)
            } else {
                let jd = item.downcast::<PyDict>().map_err(|_| {
                    PyValueError::new_err("start_kit.jokers entries are keys or {id, edition, eternal} dicts")
                })?;
                let id: String = get_opt(jd, "id")?
                    .ok_or_else(|| PyValueError::new_err("start_kit.jokers dict needs an 'id'"))?;
                let edition: Option<String> = get_opt(jd, "edition")?;
                let eternal: bool = get_opt(jd, "eternal")?.unwrap_or(false);
                make_kit_joker(&id, edition.as_deref(), eternal)
            }
            .map_err(PyValueError::new_err)?;
            kit.jokers.push(kj);
        }
    }
    kit.vouchers = get_opt(d, "vouchers")?.unwrap_or_default();
    kit.consumables = get_opt(d, "consumables")?.unwrap_or_default();
    kit.dollars = get_opt::<f64>(d, "dollars")?.unwrap_or(0.0);
    validate_explicit(&kit).map_err(PyValueError::new_err)?;
    Ok(Some(KitConfig::Explicit(kit)))
}

/// A kit as a plain dict in the explicit form (what `start_kit` accepts).
fn kit_to_py<'py>(py: Python<'py>, k: &balatro_engine::start_kit::StartKit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let jokers = PyList::empty(py);
    for j in &k.jokers {
        let jd = PyDict::new(py);
        jd.set_item("id", &j.key)?;
        jd.set_item("edition", j.edition.map(|e| e.as_str()))?;
        jd.set_item("eternal", j.eternal)?;
        jokers.append(jd)?;
    }
    d.set_item("jokers", jokers)?;
    d.set_item("vouchers", k.vouchers.clone())?;
    d.set_item("consumables", k.consumables.clone())?;
    d.set_item("dollars", k.dollars)?;
    Ok(d)
}

/// Deck argument of the helpers below: an index into `content::BACKS`, a key
/// ("b_black") or a bare colour ("black"); `None` = Red.
fn deck_index(deck: Option<&Bound<'_, PyAny>>) -> PyResult<u8> {
    let Some(d) = deck else { return Ok(0) };
    if d.is_none() {
        return Ok(0);
    }
    if let Ok(i) = d.extract::<i64>() {
        if (0..15).contains(&i) {
            return Ok(i as u8);
        }
        return Err(PyValueError::new_err("deck index must be in 0..=14"));
    }
    let s: String = d.extract()?;
    let key = if s.starts_with("b_") { s.to_lowercase() } else { format!("b_{}", s.to_lowercase()) };
    balatro_engine::content::BACKS
        .iter()
        .position(|b| b.key == key)
        .filter(|i| *i < 15)
        .map(|i| i as u8)
        .ok_or_else(|| PyValueError::new_err(format!("unknown deck {s:?}")))
}

/// Extract an optional typed value from a dict (missing / None -> None).
fn get_opt<'py, T: FromPyObject<'py>>(
    d: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract()?)),
        _ => Ok(None),
    }
}

fn opt_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract()?)),
        _ => Ok(None),
    }
}

fn need_usize(d: &Bound<'_, PyDict>, key: &str, what: &str) -> PyResult<usize> {
    opt_usize(d, key)?
        .ok_or_else(|| PyValueError::new_err(format!("action {what} requires '{key}'")))
}

fn opt_vec(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<usize>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => v.extract(),
        _ => Ok(Vec::new()),
    }
}

/// Decode an action dict. The second value is true when the dict carries
/// `"slots": "window"`: its hand indices (`cards` / `targets`) are WINDOW slots
/// (what `a_sub` / the hand tokens use), to be translated with
/// `EnvCore::action_from_window`. Without it they are real hand positions (what
/// `legal_actions()` returns).
fn decode_action(any: &Bound<'_, PyAny>) -> PyResult<(Action, bool)> {
    let d = any.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err("action must be a dict with a 'type' key")
    })?;
    let t = need_usize(d, "type", "dict")?;
    let window = match d.get_item("slots")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            match s.as_str() {
                "window" => true,
                "real" => false,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "action 'slots' must be 'window' or 'real', got {other:?}"
                    )))
                }
            }
        }
        _ => false,
    };
    use crate::spec::*;
    let a = match t {
        A_SELECT_BLIND => Action::SelectBlind,
        A_SKIP_BLIND => Action::SkipBlind,
        A_PLAY => Action::Play(opt_vec(d, "cards")?),
        A_DISCARD => Action::Discard(opt_vec(d, "cards")?),
        A_SELL_JOKER => Action::SellJoker(need_usize(d, "index", "sell_joker")?),
        A_SELL_CONSUMABLE => {
            Action::SellConsumable(need_usize(d, "index", "sell_consumable")?)
        }
        A_USE_CONSUMABLE => Action::UseConsumable(
            need_usize(d, "index", "use_consumable")?,
            opt_vec(d, "targets")?,
        ),
        A_MOVE_JOKER => Action::MoveJoker(
            need_usize(d, "index", "move_joker")?,
            need_usize(d, "to", "move_joker")?,
        ),
        A_BUY => Action::Buy(need_usize(d, "index", "buy")?),
        A_BUY_AND_USE => Action::BuyAndUse(need_usize(d, "index", "buy_and_use")?),
        A_REROLL => Action::Reroll,
        A_OPEN_PACK => Action::OpenPack(need_usize(d, "index", "open_pack")?),
        A_PICK_PACK_CARD => Action::PickPackCard(
            need_usize(d, "index", "pick_pack_card")?,
            opt_vec(d, "targets")?,
        ),
        A_SKIP_PACK => Action::SkipPack,
        A_CASH_OUT => Action::CashOut,
        A_END_SHOP => Action::EndShop,
        A_REROLL_BOSS => Action::RerollBoss,
        A_REACH => {
            // window-space slots: [outside slot, window slot] (never translated)
            let c = opt_vec(d, "cards")?;
            if c.len() != 2 {
                return Err(PyValueError::new_err(
                    "reach: 'cards' must hold two window slots [outside, window]",
                ));
            }
            Action::Reach(c[0], c[1])
        }
        A_REARRANGE_HAND => {
            return Err(IllegalActionError::new_err(
                "action type 16 (rearrange_hand) is reserved and always masked",
            ))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown action type {other}"
            )))
        }
    };
    Ok((a, window))
}

fn encode_action<'py>(py: Python<'py>, a: &Action) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("type", a.type_index())?;
    match a {
        Action::Play(c) | Action::Discard(c) => d.set_item("cards", c.clone())?,
        Action::Reach(p, s) => {
            d.set_item("cards", vec![*p, *s])?;
            d.set_item("slots", "window")?;
        }
        Action::SellJoker(i)
        | Action::SellConsumable(i)
        | Action::Buy(i)
        | Action::BuyAndUse(i)
        | Action::OpenPack(i) => d.set_item("index", *i)?,
        Action::UseConsumable(i, t) | Action::PickPackCard(i, t) => {
            d.set_item("index", *i)?;
            d.set_item("targets", t.clone())?;
        }
        Action::MoveJoker(i, j) => {
            d.set_item("index", *i)?;
            d.set_item("to", *j)?;
        }
        _ => {}
    }
    Ok(d)
}

fn resolve_seed(seed: Option<&Bound<'_, PyAny>>, auto: u64) -> PyResult<String> {
    match seed {
        None => Ok(core::seed_from_int(auto)),
        Some(v) if v.is_none() => Ok(core::seed_from_int(auto)),
        Some(v) => {
            if let Ok(s) = v.extract::<String>() {
                if s.is_empty() {
                    return Err(PyValueError::new_err("seed string must be non-empty"));
                }
                Ok(s)
            } else if let Ok(n) = v.extract::<u64>() {
                Ok(core::seed_from_int(n))
            } else if let Ok(n) = v.extract::<i64>() {
                Ok(core::seed_from_int(n as u64))
            } else {
                Err(PyValueError::new_err("seed must be int, str or None"))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Obs / mask / info -> Python dicts
// ---------------------------------------------------------------------------

fn f32_2d<'py>(
    py: Python<'py>,
    v: Vec<f32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(v.into_pyarray(py).reshape([rows, cols])?.into_any())
}

fn obs_to_py<'py>(py: Python<'py>, o: Obs) -> PyResult<Bound<'py, PyDict>> {
    use crate::spec::*;
    let d = PyDict::new(py);
    d.set_item("hand", f32_2d(py, o.hand, MAX_HAND, F_CARD)?)?;
    d.set_item("jokers_id", o.jokers_id.into_pyarray(py))?;
    d.set_item("jokers", f32_2d(py, o.jokers, MAX_JOKERS, F_JOKER)?)?;
    d.set_item("consumables_id", o.consumables_id.into_pyarray(py))?;
    d.set_item("consumables", f32_2d(py, o.consumables, MAX_CONS, F_CONS)?)?;
    d.set_item("shop_id", o.shop_id.into_pyarray(py))?;
    d.set_item("shop", f32_2d(py, o.shop, N_SHOP, F_SHOP)?)?;
    d.set_item("pack_id", o.pack_id.into_pyarray(py))?;
    d.set_item("pack", f32_2d(py, o.pack, MAX_PACK, F_CARD)?)?;
    d.set_item("pack_effect", f32_2d(py, o.pack_effect, MAX_PACK, F_CE)?)?;
    d.set_item("deck_remaining", o.deck_remaining.into_pyarray(py))?;
    d.set_item("deck_aux", o.deck_aux.into_pyarray(py))?;
    d.set_item("deck_mods", f32_2d(py, o.deck_mods, MAX_DECK_MODS, F_CARD)?)?;
    d.set_item("global", o.global.into_pyarray(py))?;
    d.set_item("global_ids", o.global_ids.into_pyarray(py))?;
    d.set_item("sub_play", f32_2d(py, o.sub_play, N_SUB, F_SUB_PLAY)?)?;
    d.set_item("g_pv", o.g_pv.into_pyarray(py))?;
    d.set_item("shop_x", f32_2d(py, o.shop_x, N_SHOP, F_SHOP_X)?)?;
    d.set_item("pack_x", f32_2d(py, o.pack_x, MAX_PACK, F_SHOP_X)?)?;
    d.set_item("jokers_x", f32_2d(py, o.jokers_x, MAX_JOKERS, F_JOKER_X)?)?;
    d.set_item("g_x", o.g_x.into_pyarray(py))?;
    d.set_item("g_r5", o.g_r5.into_pyarray(py))?;
    d.set_item("tok_r5", f32_2d(py, o.tok_r5, R5T_ROWS, F_CARD)?)?;
    d.set_item("x5", o.x5.into_pyarray(py))?;
    d.set_item("x5_id", o.x5_id.into_pyarray(py))?;
    d.set_item("g_build", o.g_build.into_pyarray(py))?;
    Ok(d)
}

fn masks_to_py<'py>(py: Python<'py>, m: &Masks) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("action_type_mask", m.action_type.to_vec().into_pyarray(py))?;
    d.set_item("card_mask", m.card.to_vec().into_pyarray(py))?;
    d.set_item("card_forced_mask", m.card_forced.to_vec().into_pyarray(py))?;
    d.set_item("joker_mask", m.joker_sell.to_vec().into_pyarray(py))?;
    d.set_item("joker_move_mask", m.joker_move.to_vec().into_pyarray(py))?;
    d.set_item(
        "consumable_sell_mask",
        m.consumable_sell.to_vec().into_pyarray(py),
    )?;
    d.set_item(
        "consumable_use_mask",
        m.consumable_use.to_vec().into_pyarray(py),
    )?;
    d.set_item("shop_mask", m.shop_buy.to_vec().into_pyarray(py))?;
    d.set_item(
        "shop_buy_and_use_mask",
        m.shop_buy_and_use.to_vec().into_pyarray(py),
    )?;
    d.set_item("pack_open_mask", m.pack_open.to_vec().into_pyarray(py))?;
    d.set_item("pack_mask", m.pack_pick.to_vec().into_pyarray(py))?;
    let sb: Vec<i32> = m.select_bounds.iter().flatten().copied().collect();
    d.set_item("select_bounds", sb.into_pyarray(py).reshape([2, 2])?)?;
    let tb: Vec<i32> = m.use_target_bounds.iter().flatten().copied().collect();
    d.set_item(
        "use_target_bounds",
        tb.into_pyarray(py).reshape([crate::spec::MAX_CONS, 2])?,
    )?;
    d.set_item("mask_x5", m.x5_vec().into_pyarray(py))?;
    let tbx: Vec<i32> = m.use_target_bounds_x.iter().flatten().copied().collect();
    d.set_item(
        "use_target_bounds_x5",
        tbx.into_pyarray(py).reshape([crate::spec::CONS_X5, 2])?,
    )?;
    let mut ps = vec![0u8; crate::spec::N_SUB];
    m.build.write_into(&mut ps);
    d.set_item("play_sub_mask", ps.into_iter().map(|x| x != 0).collect::<Vec<bool>>().into_pyarray(py))?;
    Ok(d)
}

fn info_to_py<'py>(
    py: Python<'py>,
    env: &EnvCore,
    step: Option<&StepOut>,
) -> PyResult<Bound<'py, PyDict>> {
    let g = &env.game;
    let d = PyDict::new(py);
    d.set_item("seed", &env.seed)?;
    d.set_item("ante", g.ante)?;
    d.set_item("round", g.round)?;
    d.set_item("won", g.won)?;
    d.set_item("state", format!("{:?}", g.state))?;
    d.set_item("blind", g.blind.as_ref().map(|b| b.key.clone()))?;
    d.set_item("chips", g.chips)?;
    d.set_item("blind_chips", g.blind.as_ref().map(|b| b.chips))?;
    d.set_item("dollars", g.dollars)?;
    d.set_item("hands_left", g.hands_left)?;
    d.set_item("discards_left", g.discards_left)?;
    d.set_item("steps", env.steps)?;
    // Unlock-set domain randomization: how many unlockable jokers are live
    // this episode, and exactly which (the injected set). Matches the
    // global-vector availability bitmask (spec::G_UNLOCK_MASK).
    d.set_item("unlock_count", env.unlock_bits.iter().filter(|&&b| b).count())?;
    d.set_item("unlock_keys", env.unlocked_keys())?;
    if env.config.is_v5() {
        // Env revision 5: the tier-2 vouchers and discovered tag centers of the profile.
        d.set_item("unlock_voucher_keys", env.unlocked_voucher_keys())?;
        d.set_item("discovered_tag_centers", env.discovered_tag_centers())?;
    }
    // Reverse-curriculum rung this episode was seeded from (-1 = normal reset).
    d.set_item("rung", env.last_rung)?;
    // Goal horizon: this episode's goal ante and whether its boss has fallen.
    d.set_item("goal_ante", env.goal_ante())?;
    d.set_item("goal_reached", env.goal_reached)?;
    // Challenge episodes: the challenge's id and index (into `env_spec()["CHALLENGE_IDS"]`), None / -1
    // for a plain episode. The stake of a challenge episode is 1 and its deck the Challenge Deck.
    d.set_item("challenge", env.challenge.map(|c| balatro_engine::challenge::CHALLENGES[c as usize].id))?;
    d.set_item("challenge_index", env.challenge.map_or(-1, |c| c as i32))?;
    if env.config.build.is_some() {
        // Build goals: the current goal, the decision point, the episode's counters.
        let b = &env.bs;
        d.set_item("build_goal", crate::build::build_name(b.cur))?;
        d.set_item("build_goal_start", crate::build::build_name(b.start))?;
        d.set_item("build_point", b.point)?;
        d.set_item("build_switches", b.switches)?;
        d.set_item("plays", b.plays)?;
        d.set_item("build_plays", b.goal_plays)?;
        d.set_item("type_plays", b.type_plays.to_vec())?;
    }
    if let Some(s) = step {
        d.set_item("blind_cleared", s.blind_cleared)?;
        if let Some(lp) = &s.last_play {
            let p = PyDict::new(py);
            p.set_item("hand", lp.hand_name)?;
            p.set_item("chips", lp.chips)?;
            p.set_item("mult", lp.mult)?;
            p.set_item("score", lp.score)?;
            p.set_item("dollars", lp.dollars)?;
            p.set_item("debuffed", lp.debuffed)?;
            d.set_item("last_play", p)?;
        }
    }
    Ok(d)
}

// ---------------------------------------------------------------------------
// BalatroEnv
// ---------------------------------------------------------------------------

/// Opaque cloned state for MCTS (`clone_state()` / `restore_state()`).
#[pyclass(name = "BalatroState")]
pub struct BalatroState {
    game: balatro_engine::game::Game,
    steps: u32,
    done: bool,
    seed: String,
    unlock_bits: Vec<bool>,
    voucher_unlock_bits: Vec<bool>,
    tag_discovered_bits: Vec<bool>,
    blind_discards: Vec<balatro_engine::card::Card>,
    /// Consecutive move_joker counter (move budget) — part of the env state.
    joker_moves: u32,
    /// Reach arrangement (revision 5) of the cloned state.
    reach: Vec<(u8, u8)>,
    goal: Option<i32>,
    challenge: Option<u8>,
    goal_reached: bool,
    post_goal_paid: i32,
    /// Build goals: the episode's goal and counters.
    bs: crate::build::BuildState,
}

#[pyclass(name = "BalatroEnv")]
pub struct BalatroEnv {
    core: EnvCore,
    auto_seed: u64,
}

#[pymethods]
impl BalatroEnv {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let cfg = parse_config(config)?;
        if cfg.wall_starts.is_some() {
            return Err(PyValueError::new_err(
                "wall_starts is a key of the vector env (BalatroVecEnv): a single env has no auto-reset",
            ));
        }
        Ok(BalatroEnv {
            core: EnvCore::new(cfg),
            auto_seed: 0,
        })
    }

    /// reset(seed=None) -> (obs, mask, info). int seeds map deterministically
    /// to 8-char game seeds; str seeds are used verbatim. The resolved seed
    /// is in info["seed"].
    #[pyo3(signature = (seed=None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let s = resolve_seed(seed, self.auto_seed)?;
        self.auto_seed += 1;
        self.core.reset(&s);
        let obs = obs_to_py(py, self.core.obs())?;
        let mask = masks_to_py(py, &self.core.obs_masks())?;
        let info = info_to_py(py, &self.core, None)?;
        Ok((obs, mask, info))
    }

    /// step(action_dict) -> (obs, reward, terminated, truncated, mask, info).
    /// Illegal actions raise IllegalActionError.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        action: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        f64,
        bool,
        bool,
        Bound<'py, PyDict>,
        Bound<'py, PyDict>,
    )> {
        let (a, window) = decode_action(action)?;
        // `"slots": "window"` actions (policy.actions_to_dicts) name window
        // slots; translate them to real hand positions in the current state.
        let a = if window { self.core.action_from_window(a) } else { a };
        // Masks are built once inside the step and reused for the export.
        let (out, post) = self
            .core
            .step_masked(&a, None)
            .map_err(IllegalActionError::new_err)?;
        let obs = obs_to_py(py, self.core.obs())?;
        let mask = masks_to_py(py, &post.obs_space(self.core.hand_perm()))?;
        let info = info_to_py(py, &self.core, Some(&out))?;
        Ok((obs, out.reward, out.terminated, out.truncated, mask, info))
    }

    /// Tactician statistics (flat list of `core::TS_LEN` counters, layout in
    /// `core::TS_*`); empty when no tactician is configured. `clear=True`
    /// zeroes them.
    #[pyo3(signature = (clear=true))]
    fn tactics_stats(&mut self, clear: bool) -> Vec<u64> {
        let v = self.core.tac_stats.clone();
        if clear {
            self.core.tac_stats.iter_mut().for_each(|x| *x = 0);
        }
        v
    }

    /// All currently legal actions as action dicts (search / debug).
    fn legal_actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let actions = self.core.legal_actions();
        let list = PyList::empty(py);
        for a in &actions {
            list.append(encode_action(py, a)?)?;
        }
        Ok(list)
    }

    /// to_real_action(action) -> dict: an action dict in REAL hand positions
    /// (what `legal_actions()` returns and what the real game's bridge needs).
    /// A `"slots": "window"` dict (`policy.actions_to_dicts`) is translated in
    /// the current state; a real-position dict passes through unchanged.
    fn to_real_action<'py>(
        &self,
        py: Python<'py>,
        action: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (a, window) = decode_action(action)?;
        let a = if window { self.core.action_from_window(a) } else { a };
        encode_action(py, &a)
    }

    /// to_window_action(action) -> dict: the inverse, a real-position action
    /// (e.g. from `legal_actions()`) as a `"slots": "window"` dict naming the
    /// window slots the policy interface (`a_sub`, hand tokens) uses. Differs
    /// from the input only while a Cerulean Bell card sits outside the window.
    fn to_window_action<'py>(
        &self,
        py: Python<'py>,
        action: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (a, window) = decode_action(action)?;
        let a = if window { a } else { self.core.action_to_window(a) };
        let d = encode_action(py, &a)?;
        d.set_item("slots", "window")?;
        Ok(d)
    }

    /// The masks as the policy sees them (hand indices are window slots).
    fn masks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        masks_to_py(py, &self.core.obs_masks())
    }

    fn obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        obs_to_py(py, self.core.obs())
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_py(py, &self.core, None)
    }

    /// Cheap full-state clone (Game is Clone) for MCTS.
    fn clone_state(&self) -> BalatroState {
        BalatroState {
            game: self.core.game.clone(),
            steps: self.core.steps,
            done: self.core.done,
            seed: self.core.seed.clone(),
            unlock_bits: self.core.unlock_bits.clone(),
            voucher_unlock_bits: self.core.voucher_unlock_bits.clone(),
            tag_discovered_bits: self.core.tag_discovered_bits.clone(),
            blind_discards: self.core.blind_discards.clone(),
            joker_moves: self.core.joker_moves,
            reach: self.core.reach.clone(),
            goal: self.core.goal,
            challenge: self.core.challenge,
            goal_reached: self.core.goal_reached,
            post_goal_paid: self.core.post_goal_paid,
            bs: self.core.bs.clone(),
        }
    }

    fn restore_state(&mut self, state: &BalatroState) {
        self.core.game = state.game.clone();
        self.core.steps = state.steps;
        self.core.done = state.done;
        self.core.seed = state.seed.clone();
        self.core.unlock_bits = state.unlock_bits.clone();
        self.core.voucher_unlock_bits = state.voucher_unlock_bits.clone();
        self.core.tag_discovered_bits = state.tag_discovered_bits.clone();
        self.core.blind_discards = state.blind_discards.clone();
        self.core.joker_moves = state.joker_moves;
        self.core.reach = state.reach.clone();
        self.core.goal = state.goal;
        self.core.challenge = state.challenge;
        self.core.goal_reached = state.goal_reached;
        self.core.post_goal_paid = state.post_goal_paid;
        self.core.bs = state.bs.clone();
    }

    /// Reverse-curriculum state builder (research only; NEVER an eval claim).
    ///
    /// Overwrites the CURRENT game's jokers and hand with a constructed setup,
    /// so discovery/rollouts can START from a completed exponential engine and
    /// experience its (outcome-only) payoff. Must be called AFTER
    /// reset()+select_blind so the game is already in SelectingHand with all
    /// machinery live; read obs()/masks() afterward.
    ///
    /// `hand` entries are (rank_id 2..=14, enhancement, suit). enhancement in
    /// {none,bonus,mult,wild,glass,steel,stone,gold,lucky}; suit in
    /// {spades,hearts,clubs,diamonds}. All constructed cards/jokers are ordinary
    /// engine-representable objects (Steel-converted deck + Baron + Blueprint +
    /// held Kings is a fully reachable real-game state) — the builder only
    /// SEEDS a start state, it never alters scoring.
    #[pyo3(signature = (jokers, hand, ante=None, consumables=None, wall=None, levels=None))]
    fn debug_build(
        &mut self,
        jokers: Vec<String>,
        hand: Vec<(i32, String, String)>,
        ante: Option<i32>,
        consumables: Option<Vec<String>>,
        wall: Option<f64>,
        levels: Option<Vec<(String, i32)>>,
    ) -> PyResult<()> {
        self.core
            .build_hand_rung(
                &jokers,
                &hand,
                &consumables.unwrap_or_default(),
                &levels.unwrap_or_default(),
                ante,
                wall,
                0,
            )
            .map_err(PyValueError::new_err)
    }

    /// Test / research: from a fresh `reset()`, start the ante's boss round with
    /// the boss `boss` (e.g. "bl_final_bell") and a `hand_size`-card hand. Used
    /// by the hand-window tests (hands beyond the 10-slot window). Never an
    /// eval claim.
    fn debug_boss_round(&mut self, boss: &str, hand_size: i64) -> PyResult<()> {
        self.core.build_boss_round(boss, hand_size).map_err(PyValueError::new_err)
    }

    /// Reverse-curriculum R2 (acquire-a-piece) start state: seeds a SHOP with
    /// `shop_jokers` buyable, the run `deck` pre-converted, `dollars` to spend,
    /// and a benign `boss` on deck at `ante`. Call after reset() (BlindSelect);
    /// it drives the game to Shop. Research only — never an eval claim.
    #[pyo3(signature = (jokers, deck, shop_jokers, ante, dollars, boss="bl_ox"))]
    fn debug_build_shop(
        &mut self,
        jokers: Vec<String>,
        deck: Vec<(i32, String, String)>,
        shop_jokers: Vec<String>,
        ante: i32,
        dollars: f64,
        boss: &str,
    ) -> PyResult<()> {
        self.core
            .build_shop_rung(&jokers, &deck, &shop_jokers, ante, dollars, boss, 0)
            .map_err(PyValueError::new_err)
    }

    /// Information-set determinization for the FAIR hidden-information search.
    ///
    /// Resamples the current game into a world consistent with only the
    /// agent's observations: the draw-pile order and every face-down card's
    /// identity are redrawn from the same pooled multiset the obs exposes,
    /// and the future RNG is resampled. `seed` makes it reproducible.
    ///
    /// The MCTS pattern is: `restore_state(node)` -> `determinize(sim_seed)`
    /// -> read `obs()` / `masks()` / `step()` in the sampled world. Call a
    /// fresh `seed` per simulation so the search averages over the info set.
    ///
    /// NEVER call this in the perfect-information "god-mode" benchmark — that
    /// mode deliberately searches the true state (it cheats by design and must
    /// never feed training targets).
    fn determinize(&mut self, seed: u64) {
        self.core.game.determinize(seed);
    }

    /// Number of face-down (hidden-identity) cards currently in hand, and the
    /// draw-pile size — the hidden-information footprint of the state. Lets the
    /// search cheaply detect whether determinization changes anything here.
    fn hidden_info(&self) -> (usize, usize) {
        (
            self.core.game.face_down_hand_slots().len(),
            self.core.game.deck.cards.len(),
        )
    }

    #[getter]
    fn seed(&self) -> String {
        self.core.seed.clone()
    }

    #[getter]
    fn done(&self) -> bool {
        self.core.done
    }
}

// ---------------------------------------------------------------------------
// BalatroVecEnv
// ---------------------------------------------------------------------------

/// Raw base pointers of the per-field batch arrays of the DICT API (one big
/// Vec per obs key); worker `i` carves its slot out of every one of them, so
/// the obs is written straight into the batch (no per-env Obs, no stacking).
struct ObsBatch {
    hand: *mut f32,
    jokers_id: *mut i64,
    jokers: *mut f32,
    consumables_id: *mut i64,
    consumables: *mut f32,
    shop_id: *mut i64,
    shop: *mut f32,
    pack_id: *mut i64,
    pack: *mut f32,
    pack_effect: *mut f32,
    deck_remaining: *mut f32,
    deck_aux: *mut f32,
    deck_mods: *mut f32,
    global: *mut f32,
    global_ids: *mut i64,
    sub_play: *mut f32,
    g_pv: *mut f32,
    shop_x: *mut f32,
    pack_x: *mut f32,
    jokers_x: *mut f32,
    g_x: *mut f32,
    g_r5: *mut f32,
    tok_r5: *mut f32,
    x5: *mut f32,
    x5_id: *mut i64,
    g_build: *mut f32,
}
unsafe impl Send for ObsBatch {}
unsafe impl Sync for ObsBatch {}

struct ObsVecs {
    hand: Vec<f32>,
    jokers_id: Vec<i64>,
    jokers: Vec<f32>,
    consumables_id: Vec<i64>,
    consumables: Vec<f32>,
    shop_id: Vec<i64>,
    shop: Vec<f32>,
    pack_id: Vec<i64>,
    pack: Vec<f32>,
    pack_effect: Vec<f32>,
    deck_remaining: Vec<f32>,
    deck_aux: Vec<f32>,
    deck_mods: Vec<f32>,
    global: Vec<f32>,
    global_ids: Vec<i64>,
    sub_play: Vec<f32>,
    g_pv: Vec<f32>,
    shop_x: Vec<f32>,
    pack_x: Vec<f32>,
    jokers_x: Vec<f32>,
    g_x: Vec<f32>,
    g_r5: Vec<f32>,
    tok_r5: Vec<f32>,
    x5: Vec<f32>,
    x5_id: Vec<i64>,
    g_build: Vec<f32>,
}

impl ObsVecs {
    fn new(n: usize) -> Self {
        use crate::spec::*;
        ObsVecs {
            hand: vec![0.0; n * MAX_HAND * F_CARD],
            jokers_id: vec![0; n * MAX_JOKERS],
            jokers: vec![0.0; n * MAX_JOKERS * F_JOKER],
            consumables_id: vec![0; n * MAX_CONS],
            consumables: vec![0.0; n * MAX_CONS * F_CONS],
            shop_id: vec![0; n * N_SHOP],
            shop: vec![0.0; n * N_SHOP * F_SHOP],
            pack_id: vec![0; n * MAX_PACK],
            pack: vec![0.0; n * MAX_PACK * F_CARD],
            pack_effect: vec![0.0; n * MAX_PACK * F_CE],
            deck_remaining: vec![0.0; n * DECK_REMAINING],
            deck_aux: vec![0.0; n * DECK_AUX],
            deck_mods: vec![0.0; n * MAX_DECK_MODS * F_CARD],
            global: vec![0.0; n * GLOBAL_LEN],
            global_ids: vec![0; n * GLOBAL_IDS_LEN],
            sub_play: vec![0.0; n * N_SUB * F_SUB_PLAY],
            g_pv: vec![0.0; n * G_PV_LEN],
            shop_x: vec![0.0; n * N_SHOP * F_SHOP_X],
            pack_x: vec![0.0; n * MAX_PACK * F_SHOP_X],
            jokers_x: vec![0.0; n * MAX_JOKERS * F_JOKER_X],
            g_x: vec![0.0; n * G_X_LEN],
            g_r5: vec![0.0; n * G_R5_LEN],
            tok_r5: vec![0.0; n * R5T_ROWS * F_CARD],
            x5: vec![0.0; n * X5_LEN],
            x5_id: vec![0; n * X5_ID_LEN],
            g_build: vec![0.0; n * G_BUILD_LEN],
        }
    }

    fn ptrs(&mut self) -> ObsBatch {
        ObsBatch {
            hand: self.hand.as_mut_ptr(),
            jokers_id: self.jokers_id.as_mut_ptr(),
            jokers: self.jokers.as_mut_ptr(),
            consumables_id: self.consumables_id.as_mut_ptr(),
            consumables: self.consumables.as_mut_ptr(),
            shop_id: self.shop_id.as_mut_ptr(),
            shop: self.shop.as_mut_ptr(),
            pack_id: self.pack_id.as_mut_ptr(),
            pack: self.pack.as_mut_ptr(),
            pack_effect: self.pack_effect.as_mut_ptr(),
            deck_remaining: self.deck_remaining.as_mut_ptr(),
            deck_aux: self.deck_aux.as_mut_ptr(),
            deck_mods: self.deck_mods.as_mut_ptr(),
            global: self.global.as_mut_ptr(),
            global_ids: self.global_ids.as_mut_ptr(),
            sub_play: self.sub_play.as_mut_ptr(),
            g_pv: self.g_pv.as_mut_ptr(),
            shop_x: self.shop_x.as_mut_ptr(),
            pack_x: self.pack_x.as_mut_ptr(),
            jokers_x: self.jokers_x.as_mut_ptr(),
            g_x: self.g_x.as_mut_ptr(),
            g_r5: self.g_r5.as_mut_ptr(),
            tok_r5: self.tok_r5.as_mut_ptr(),
            x5: self.x5.as_mut_ptr(),
            x5_id: self.x5_id.as_mut_ptr(),
            g_build: self.g_build.as_mut_ptr(),
        }
    }

    fn into_py<'py>(self, py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyDict>> {
        use crate::spec::*;
        let d = PyDict::new(py);
        d.set_item("hand", self.hand.into_pyarray(py).reshape([n, MAX_HAND, F_CARD])?)?;
        d.set_item("jokers_id", self.jokers_id.into_pyarray(py).reshape([n, MAX_JOKERS])?)?;
        d.set_item("jokers", self.jokers.into_pyarray(py).reshape([n, MAX_JOKERS, F_JOKER])?)?;
        d.set_item(
            "consumables_id",
            self.consumables_id.into_pyarray(py).reshape([n, MAX_CONS])?,
        )?;
        d.set_item(
            "consumables",
            self.consumables.into_pyarray(py).reshape([n, MAX_CONS, F_CONS])?,
        )?;
        d.set_item("shop_id", self.shop_id.into_pyarray(py).reshape([n, N_SHOP])?)?;
        d.set_item("shop", self.shop.into_pyarray(py).reshape([n, N_SHOP, F_SHOP])?)?;
        d.set_item("pack_id", self.pack_id.into_pyarray(py).reshape([n, MAX_PACK])?)?;
        d.set_item("pack", self.pack.into_pyarray(py).reshape([n, MAX_PACK, F_CARD])?)?;
        d.set_item(
            "pack_effect",
            self.pack_effect.into_pyarray(py).reshape([n, MAX_PACK, F_CE])?,
        )?;
        d.set_item(
            "deck_remaining",
            self.deck_remaining.into_pyarray(py).reshape([n, DECK_REMAINING])?,
        )?;
        d.set_item("deck_aux", self.deck_aux.into_pyarray(py).reshape([n, DECK_AUX])?)?;
        d.set_item(
            "deck_mods",
            self.deck_mods.into_pyarray(py).reshape([n, MAX_DECK_MODS, F_CARD])?,
        )?;
        d.set_item("global", self.global.into_pyarray(py).reshape([n, GLOBAL_LEN])?)?;
        d.set_item(
            "global_ids",
            self.global_ids.into_pyarray(py).reshape([n, GLOBAL_IDS_LEN])?,
        )?;
        d.set_item(
            "sub_play",
            self.sub_play.into_pyarray(py).reshape([n, N_SUB, F_SUB_PLAY])?,
        )?;
        d.set_item("g_pv", self.g_pv.into_pyarray(py).reshape([n, G_PV_LEN])?)?;
        d.set_item("shop_x", self.shop_x.into_pyarray(py).reshape([n, N_SHOP, F_SHOP_X])?)?;
        d.set_item("pack_x", self.pack_x.into_pyarray(py).reshape([n, MAX_PACK, F_SHOP_X])?)?;
        d.set_item(
            "jokers_x",
            self.jokers_x.into_pyarray(py).reshape([n, MAX_JOKERS, F_JOKER_X])?,
        )?;
        d.set_item("g_x", self.g_x.into_pyarray(py).reshape([n, G_X_LEN])?)?;
        d.set_item("g_r5", self.g_r5.into_pyarray(py).reshape([n, G_R5_LEN])?)?;
        d.set_item(
            "tok_r5",
            self.tok_r5.into_pyarray(py).reshape([n, R5T_ROWS, F_CARD])?,
        )?;
        d.set_item("x5", self.x5.into_pyarray(py).reshape([n, X5_LEN])?)?;
        d.set_item("x5_id", self.x5_id.into_pyarray(py).reshape([n, X5_ID_LEN])?)?;
        d.set_item("g_build", self.g_build.into_pyarray(py).reshape([n, G_BUILD_LEN])?)?;
        Ok(d)
    }
}

impl ObsBatch {
    /// Slot `i`'s zero-initialised view into the batch arrays.
    ///
    /// SAFETY: the arrays hold >= i+1 slots and no other worker touches slot i.
    unsafe fn slot(&self, i: usize) -> crate::core::ObsMut<'_> {
        use crate::spec::*;
        use std::slice::from_raw_parts_mut as s;
        crate::core::ObsMut {
            hand: s(self.hand.add(i * MAX_HAND * F_CARD), MAX_HAND * F_CARD),
            jokers_id: s(self.jokers_id.add(i * MAX_JOKERS), MAX_JOKERS),
            jokers: s(self.jokers.add(i * MAX_JOKERS * F_JOKER), MAX_JOKERS * F_JOKER),
            consumables_id: s(self.consumables_id.add(i * MAX_CONS), MAX_CONS),
            consumables: s(self.consumables.add(i * MAX_CONS * F_CONS), MAX_CONS * F_CONS),
            shop_id: s(self.shop_id.add(i * N_SHOP), N_SHOP),
            shop: s(self.shop.add(i * N_SHOP * F_SHOP), N_SHOP * F_SHOP),
            pack_id: s(self.pack_id.add(i * MAX_PACK), MAX_PACK),
            pack: s(self.pack.add(i * MAX_PACK * F_CARD), MAX_PACK * F_CARD),
            pack_effect: s(self.pack_effect.add(i * MAX_PACK * F_CE), MAX_PACK * F_CE),
            deck_remaining: s(self.deck_remaining.add(i * DECK_REMAINING), DECK_REMAINING),
            deck_aux: s(self.deck_aux.add(i * DECK_AUX), DECK_AUX),
            deck_mods: s(
                self.deck_mods.add(i * MAX_DECK_MODS * F_CARD),
                MAX_DECK_MODS * F_CARD,
            ),
            global: s(self.global.add(i * GLOBAL_LEN), GLOBAL_LEN),
            global_ids: s(self.global_ids.add(i * GLOBAL_IDS_LEN), GLOBAL_IDS_LEN),
            sub_play: s(
                self.sub_play.add(i * N_SUB * F_SUB_PLAY),
                N_SUB * F_SUB_PLAY,
            ),
            g_pv: s(self.g_pv.add(i * G_PV_LEN), G_PV_LEN),
            shop_x: s(self.shop_x.add(i * N_SHOP * F_SHOP_X), N_SHOP * F_SHOP_X),
            pack_x: s(self.pack_x.add(i * MAX_PACK * F_SHOP_X), MAX_PACK * F_SHOP_X),
            jokers_x: s(
                self.jokers_x.add(i * MAX_JOKERS * F_JOKER_X),
                MAX_JOKERS * F_JOKER_X,
            ),
            g_x: s(self.g_x.add(i * G_X_LEN), G_X_LEN),
            g_r5: s(self.g_r5.add(i * G_R5_LEN), G_R5_LEN),
            tok_r5: s(
                self.tok_r5.add(i * R5T_ROWS * F_CARD),
                R5T_ROWS * F_CARD,
            ),
            x5: s(self.x5.add(i * X5_LEN), X5_LEN),
            x5_id: s(self.x5_id.add(i * X5_ID_LEN), X5_ID_LEN),
            g_build: s(self.g_build.add(i * G_BUILD_LEN), G_BUILD_LEN),
        }
    }
}

fn stack_masks<'a, 'py>(
    py: Python<'py>,
    n: usize,
    all: impl Iterator<Item = &'a Masks> + Clone,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::spec::*;
    let d = PyDict::new(py);
    macro_rules! stack_bool {
        ($name:literal, $field:ident, $dim:expr) => {{
            let mut v: Vec<bool> = Vec::with_capacity(n * $dim);
            for m in all.clone() {
                v.extend_from_slice(&m.$field);
            }
            d.set_item($name, v.into_pyarray(py).reshape([n, $dim])?)?;
        }};
    }
    stack_bool!("action_type_mask", action_type, N_ACTION_TYPES);
    stack_bool!("card_mask", card, MAX_HAND);
    stack_bool!("card_forced_mask", card_forced, MAX_HAND);
    stack_bool!("joker_mask", joker_sell, MAX_JOKERS);
    stack_bool!("joker_move_mask", joker_move, MAX_JOKERS);
    stack_bool!("consumable_sell_mask", consumable_sell, MAX_CONS);
    stack_bool!("consumable_use_mask", consumable_use, MAX_CONS);
    stack_bool!("shop_mask", shop_buy, N_SHOP);
    stack_bool!("shop_buy_and_use_mask", shop_buy_and_use, N_SHOP);
    stack_bool!("pack_open_mask", pack_open, N_PACKS);
    stack_bool!("pack_mask", pack_pick, MAX_PACK);
    let mut sb: Vec<i32> = Vec::with_capacity(n * 4);
    for m in all.clone() {
        sb.extend(m.select_bounds.iter().flatten());
    }
    d.set_item("select_bounds", sb.into_pyarray(py).reshape([n, 2, 2])?)?;
    let mut tb: Vec<i32> = Vec::with_capacity(n * MAX_CONS * 2);
    for m in all.clone() {
        tb.extend(m.use_target_bounds.iter().flatten());
    }
    d.set_item(
        "use_target_bounds",
        tb.into_pyarray(py).reshape([n, MAX_CONS, 2])?,
    )?;
    let mut mx: Vec<bool> = Vec::with_capacity(n * MASK_X5_LEN);
    for m in all.clone() {
        mx.extend(m.x5_vec());
    }
    d.set_item("mask_x5", mx.into_pyarray(py).reshape([n, MASK_X5_LEN])?)?;
    let mut tbx: Vec<i32> = Vec::with_capacity(n * CONS_X5 * 2);
    for m in all.clone() {
        tbx.extend(m.use_target_bounds_x.iter().flatten());
    }
    d.set_item(
        "use_target_bounds_x5",
        tbx.into_pyarray(py).reshape([n, CONS_X5, 2])?,
    )?;
    let mut ps = vec![0u8; n * N_SUB];
    for (k, m) in all.enumerate() {
        m.build.write_into(&mut ps[k * N_SUB..(k + 1) * N_SUB]);
    }
    let ps: Vec<bool> = ps.into_iter().map(|x| x != 0).collect();
    d.set_item("play_sub_mask", ps.into_pyarray(py).reshape([n, N_SUB])?)?;
    Ok(d)
}

// ---- caller-bindable packed buffers ---------------------------------------

/// Keys accepted by `bind_buffers` / returned by `buffers()`.
const BUF_KEYS: [&str; 24] = [
    "obs_f",
    "obs_i",
    "mask_b",
    "mask_i",
    "reward",
    "terminated",
    "truncated",
    "blind_cleared",
    "fallback",
    "final_ante",
    "final_won",
    "final_rung",
    "final_goal",
    "final_goal_reached",
    "final_restart",
    "final_stake",
    "final_challenge",
    "final_build",
    "final_build_end",
    "final_build_switches",
    "final_plays",
    "final_build_plays",
    "build_point",
    "final_build_plain",
];

/// The six build-goal `final_*` buffers, in the order of `OutPtrs::final_build`.
const BUILD_FIN_KEYS: [&str; 6] = [
    "final_build",
    "final_build_end",
    "final_build_switches",
    "final_plays",
    "final_build_plays",
    "final_build_plain",
];

/// The persistent output buffers of the array API. Always numpy arrays: either
/// allocated here (Rust-owned defaults) or provided by the caller (e.g. numpy
/// views of pinned torch tensors). Holding the `Py` handles keeps every owner
/// alive for as long as the env uses them.
struct BufSet {
    obs_f: Py<PyArrayDyn<f32>>,
    obs_i: Py<PyArrayDyn<i64>>,
    mask_b: Py<PyArrayDyn<u8>>,
    mask_i: Py<PyArrayDyn<i32>>,
    reward: Py<PyArrayDyn<f32>>,
    terminated: Py<PyArrayDyn<u8>>,
    truncated: Py<PyArrayDyn<u8>>,
    blind_cleared: Py<PyArrayDyn<u8>>,
    fallback: Py<PyArrayDyn<u8>>,
    final_ante: Py<PyArrayDyn<i32>>,
    final_won: Py<PyArrayDyn<u8>>,
    final_rung: Py<PyArrayDyn<i32>>,
    final_goal: Py<PyArrayDyn<i32>>,
    final_goal_reached: Py<PyArrayDyn<u8>>,
    final_restart: Py<PyArrayDyn<i32>>,
    final_stake: Py<PyArrayDyn<i32>>,
    final_challenge: Py<PyArrayDyn<i32>>,
    final_build: [Py<PyArrayDyn<i32>>; 6],
    build_point: Py<PyArrayDyn<u8>>,
}

/// Validate (or allocate) one buffer. A caller-provided array must be an
/// `ndarray` of exactly `T`, exactly `shape`, C-contiguous, aligned, writeable.
fn take_buf<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    user: Option<&Bound<'py, PyAny>>,
    name: &str,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let Some(obj) = user.filter(|o| !o.is_none()) else {
        return Ok(PyArrayDyn::<T>::zeros(py, shape.to_vec(), false));
    };
    let arr = obj.downcast::<PyArrayDyn<T>>().map_err(|_| {
        PyTypeError::new_err(format!(
            "buffer {name:?}: expected a numpy.ndarray with element type {} \
             (a torch tensor must be passed as tensor.numpy())",
            std::any::type_name::<T>()
        ))
    })?;
    if arr.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "buffer {name:?}: shape {:?} != required {:?}",
            arr.shape(),
            shape
        )));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "buffer {name:?} must be C-contiguous"
        )));
    }
    if (arr.data() as usize) % std::mem::align_of::<T>() != 0 {
        return Err(PyValueError::new_err(format!("buffer {name:?} is misaligned")));
    }
    // Writeable? (a read-only array makes the borrow fail.)
    arr.try_readwrite().map_err(|e| {
        PyValueError::new_err(format!("buffer {name:?} is not writeable: {e}"))
    })?;
    Ok(arr.clone())
}

impl BufSet {
    fn build(py: Python<'_>, n: usize, user: Option<&Bound<'_, PyDict>>) -> PyResult<BufSet> {
        use crate::packed::*;
        if let Some(d) = user {
            for (k, _) in d.iter() {
                let k: String = k.extract()?;
                if !BUF_KEYS.contains(&k.as_str()) {
                    return Err(PyKeyError::new_err(format!(
                        "unknown buffer {k:?}; valid keys: {BUF_KEYS:?}"
                    )));
                }
            }
        }
        let get = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            match user {
                Some(d) => d.get_item(k),
                None => Ok(None),
            }
        };
        let b = BufSet {
            obs_f: take_buf::<f32>(py, get("obs_f")?.as_ref(), "obs_f", &[n, OBS_F])?.unbind(),
            obs_i: take_buf::<i64>(py, get("obs_i")?.as_ref(), "obs_i", &[n, OBS_I])?.unbind(),
            mask_b: take_buf::<u8>(py, get("mask_b")?.as_ref(), "mask_b", &[n, MASK_B])?.unbind(),
            mask_i: take_buf::<i32>(py, get("mask_i")?.as_ref(), "mask_i", &[n, MASK_I])?.unbind(),
            reward: take_buf::<f32>(py, get("reward")?.as_ref(), "reward", &[n])?.unbind(),
            terminated: take_buf::<u8>(py, get("terminated")?.as_ref(), "terminated", &[n])?
                .unbind(),
            truncated: take_buf::<u8>(py, get("truncated")?.as_ref(), "truncated", &[n])?.unbind(),
            blind_cleared: take_buf::<u8>(
                py,
                get("blind_cleared")?.as_ref(),
                "blind_cleared",
                &[n],
            )?
            .unbind(),
            fallback: take_buf::<u8>(py, get("fallback")?.as_ref(), "fallback", &[n])?.unbind(),
            final_ante: take_buf::<i32>(py, get("final_ante")?.as_ref(), "final_ante", &[n])?
                .unbind(),
            final_won: take_buf::<u8>(py, get("final_won")?.as_ref(), "final_won", &[n])?.unbind(),
            final_rung: take_buf::<i32>(py, get("final_rung")?.as_ref(), "final_rung", &[n])?
                .unbind(),
            final_goal: take_buf::<i32>(py, get("final_goal")?.as_ref(), "final_goal", &[n])?
                .unbind(),
            final_goal_reached: take_buf::<u8>(
                py,
                get("final_goal_reached")?.as_ref(),
                "final_goal_reached",
                &[n],
            )?
            .unbind(),
            final_restart: take_buf::<i32>(py, get("final_restart")?.as_ref(), "final_restart", &[n])?
                .unbind(),
            final_stake: take_buf::<i32>(py, get("final_stake")?.as_ref(), "final_stake", &[n])?
                .unbind(),
            final_challenge: take_buf::<i32>(py, get("final_challenge")?.as_ref(), "final_challenge", &[n])?
                .unbind(),
            final_build: {
                let mut v = Vec::with_capacity(BUILD_FIN_KEYS.len());
                for k in BUILD_FIN_KEYS {
                    v.push(take_buf::<i32>(py, get(k)?.as_ref(), k, &[n])?.unbind());
                }
                v.try_into().map_err(|_| PyValueError::new_err("build buffers"))?
            },
            build_point: take_buf::<u8>(py, get("build_point")?.as_ref(), "build_point", &[n])?
                .unbind(),
        };
        b.check_disjoint(py)?;
        Ok(b)
    }

    /// No two buffers may share a byte (the parallel writers assume disjoint
    /// memory, and a caller aliasing e.g. `reward` with `terminated` would be
    /// an aliasing bug on our side).
    fn ranges(&self, py: Python<'_>) -> Vec<(&'static str, (usize, usize))> {
        fn range<T: numpy::Element>(py: Python<'_>, a: &Py<PyArrayDyn<T>>) -> (usize, usize) {
            let b = a.bind(py);
            let start = b.data() as usize;
            (start, start + b.len() * std::mem::size_of::<T>())
        }
        vec![
            ("obs_f", range(py, &self.obs_f)),
            ("obs_i", range(py, &self.obs_i)),
            ("mask_b", range(py, &self.mask_b)),
            ("mask_i", range(py, &self.mask_i)),
            ("reward", range(py, &self.reward)),
            ("terminated", range(py, &self.terminated)),
            ("truncated", range(py, &self.truncated)),
            ("blind_cleared", range(py, &self.blind_cleared)),
            ("fallback", range(py, &self.fallback)),
            ("final_ante", range(py, &self.final_ante)),
            ("final_won", range(py, &self.final_won)),
            ("final_rung", range(py, &self.final_rung)),
            ("final_goal", range(py, &self.final_goal)),
            ("final_goal_reached", range(py, &self.final_goal_reached)),
            ("final_restart", range(py, &self.final_restart)),
            ("final_stake", range(py, &self.final_stake)),
            ("final_challenge", range(py, &self.final_challenge)),
            ("final_build", range(py, &self.final_build[0])),
            ("final_build_end", range(py, &self.final_build[1])),
            ("final_build_switches", range(py, &self.final_build[2])),
            ("final_plays", range(py, &self.final_build[3])),
            ("final_build_plays", range(py, &self.final_build[4])),
            ("build_point", range(py, &self.build_point)),
            ("final_build_plain", range(py, &self.final_build[5])),
        ]
    }

    /// An action input array may not alias any output buffer (the workers read
    /// the actions while writing the outputs).
    fn check_inputs_disjoint(
        &self,
        py: Python<'_>,
        inputs: &[(&'static str, &[i64])],
    ) -> PyResult<()> {
        let ranges = self.ranges(py);
        for (name, a) in inputs {
            let s = a.as_ptr() as usize;
            let e = s + std::mem::size_of_val(*a);
            for (bn, (bs, be)) in &ranges {
                if s < *be && *bs < e {
                    return Err(PyValueError::new_err(format!(
                        "action array {name:?} overlaps output buffer {bn:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn check_disjoint(&self, py: Python<'_>) -> PyResult<()> {
        let mut r = self.ranges(py);
        r.sort_by_key(|(_, (s, _))| *s);
        for w in r.windows(2) {
            if w[0].1 .1 > w[1].1 .0 {
                return Err(PyValueError::new_err(format!(
                    "buffers {:?} and {:?} overlap in memory",
                    w[0].0, w[1].0
                )));
            }
        }
        Ok(())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("obs_f", self.obs_f.bind(py))?;
        d.set_item("obs_i", self.obs_i.bind(py))?;
        d.set_item("mask_b", self.mask_b.bind(py))?;
        d.set_item("mask_i", self.mask_i.bind(py))?;
        d.set_item("reward", self.reward.bind(py))?;
        d.set_item("terminated", self.terminated.bind(py))?;
        d.set_item("truncated", self.truncated.bind(py))?;
        d.set_item("blind_cleared", self.blind_cleared.bind(py))?;
        d.set_item("fallback", self.fallback.bind(py))?;
        d.set_item("final_ante", self.final_ante.bind(py))?;
        d.set_item("final_won", self.final_won.bind(py))?;
        d.set_item("final_rung", self.final_rung.bind(py))?;
        d.set_item("final_goal", self.final_goal.bind(py))?;
        d.set_item("final_goal_reached", self.final_goal_reached.bind(py))?;
        d.set_item("final_restart", self.final_restart.bind(py))?;
        d.set_item("final_stake", self.final_stake.bind(py))?;
        d.set_item("final_challenge", self.final_challenge.bind(py))?;
        for (k, a) in BUILD_FIN_KEYS.iter().zip(&self.final_build) {
            d.set_item(*k, a.bind(py))?;
        }
        d.set_item("build_point", self.build_point.bind(py))?;
        Ok(d)
    }
}

/// Exclusive borrows of all 14 buffers for the duration of one call, plus the
/// raw pointers the parallel region writes through. The guards (numpy's
/// dynamic borrow flags) are held until the call returns, so nothing in Rust
/// can borrow the same arrays meanwhile; the pointers are only used while the
/// guards are alive.
struct BufGuards<'py> {
    _g: (
        PyReadwriteArray<'py, f32, numpy::IxDyn>,
        PyReadwriteArray<'py, i64, numpy::IxDyn>,
        PyReadwriteArray<'py, u8, numpy::IxDyn>,
        PyReadwriteArray<'py, i32, numpy::IxDyn>,
        PyReadwriteArray<'py, f32, numpy::IxDyn>,
        [PyReadwriteArray<'py, u8, numpy::IxDyn>; 7],
        [PyReadwriteArray<'py, i32, numpy::IxDyn>; 12],
    ),
    ptrs: OutPtrs,
}

impl BufSet {
    fn lock<'py>(&self, py: Python<'py>, n: usize) -> PyResult<BufGuards<'py>> {
        use crate::packed::*;
        fn rw<'py, T: numpy::Element>(
            py: Python<'py>,
            a: &Py<PyArrayDyn<T>>,
            name: &str,
            len: usize,
        ) -> PyResult<PyReadwriteArray<'py, T, numpy::IxDyn>> {
            let b = a.bind(py);
            // The array object cannot change shape under us (resizing needs
            // refcheck=False and is documented as unsupported) -- re-verify
            // anyway; it is a few integer compares.
            if b.len() != len || !b.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "buffer {name:?} changed shape/layout since bind_buffers"
                )));
            }
            b.try_readwrite().map_err(|e| {
                PyValueError::new_err(format!("buffer {name:?} cannot be borrowed: {e}"))
            })
        }
        let mut obs_f = rw(py, &self.obs_f, "obs_f", n * OBS_F)?;
        let mut obs_i = rw(py, &self.obs_i, "obs_i", n * OBS_I)?;
        let mut mask_b = rw(py, &self.mask_b, "mask_b", n * MASK_B)?;
        let mut mask_i = rw(py, &self.mask_i, "mask_i", n * MASK_I)?;
        let mut reward = rw(py, &self.reward, "reward", n)?;
        let mut terminated = rw(py, &self.terminated, "terminated", n)?;
        let mut truncated = rw(py, &self.truncated, "truncated", n)?;
        let mut blind_cleared = rw(py, &self.blind_cleared, "blind_cleared", n)?;
        let mut fallback = rw(py, &self.fallback, "fallback", n)?;
        let mut final_ante = rw(py, &self.final_ante, "final_ante", n)?;
        let mut final_won = rw(py, &self.final_won, "final_won", n)?;
        let mut final_rung = rw(py, &self.final_rung, "final_rung", n)?;
        let mut final_goal = rw(py, &self.final_goal, "final_goal", n)?;
        let mut final_goal_reached = rw(py, &self.final_goal_reached, "final_goal_reached", n)?;
        let mut final_restart = rw(py, &self.final_restart, "final_restart", n)?;
        let mut final_stake = rw(py, &self.final_stake, "final_stake", n)?;
        let mut final_challenge = rw(py, &self.final_challenge, "final_challenge", n)?;
        let mut fb0 = rw(py, &self.final_build[0], BUILD_FIN_KEYS[0], n)?;
        let mut fb1 = rw(py, &self.final_build[1], BUILD_FIN_KEYS[1], n)?;
        let mut fb2 = rw(py, &self.final_build[2], BUILD_FIN_KEYS[2], n)?;
        let mut fb3 = rw(py, &self.final_build[3], BUILD_FIN_KEYS[3], n)?;
        let mut fb4 = rw(py, &self.final_build[4], BUILD_FIN_KEYS[4], n)?;
        let mut fb5 = rw(py, &self.final_build[5], BUILD_FIN_KEYS[5], n)?;
        let mut build_point = rw(py, &self.build_point, "build_point", n)?;
        let nc = |_| PyValueError::new_err("buffer is not contiguous");
        let ptrs = OutPtrs {
            n,
            obs_f: obs_f.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            obs_i: obs_i.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            mask_b: mask_b.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            mask_i: mask_i.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            reward: reward.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            terminated: terminated.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            truncated: truncated.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            blind_cleared: blind_cleared.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            fallback: fallback.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_ante: final_ante.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_won: final_won.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_rung: final_rung.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_goal: final_goal.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_goal_reached: final_goal_reached.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_restart: final_restart.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_stake: final_stake.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_challenge: final_challenge.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            final_build: [
                fb0.as_slice_mut().map_err(nc)?.as_mut_ptr(),
                fb1.as_slice_mut().map_err(nc)?.as_mut_ptr(),
                fb2.as_slice_mut().map_err(nc)?.as_mut_ptr(),
                fb3.as_slice_mut().map_err(nc)?.as_mut_ptr(),
                fb4.as_slice_mut().map_err(nc)?.as_mut_ptr(),
                fb5.as_slice_mut().map_err(nc)?.as_mut_ptr(),
            ],
            build_point: build_point.as_slice_mut().map_err(nc)?.as_mut_ptr(),
        };
        Ok(BufGuards {
            _g: (
                obs_f,
                obs_i,
                mask_b,
                mask_i,
                reward,
                [terminated, truncated, blind_cleared, fallback, final_won, final_goal_reached, build_point],
                [final_ante, final_rung, final_goal, final_restart, final_stake, final_challenge, fb0, fb1, fb2, fb3, fb4, fb5],
            ),
            ptrs,
        })
    }
}

#[pyclass(name = "BalatroVecEnv")]
pub struct BalatroVecEnv {
    core: VecCore,
    bufs: Option<BufSet>,
    /// What-if snapshots (whatif.rs).
    wi: whatif::Store,
    experts: Option<expert_py::ExpertBank>,
}

#[pymethods]
impl BalatroVecEnv {
    /// `BalatroVecEnv(n, config=None, threads=None)`. `threads=None` runs the
    /// parallel work on rayon's global pool (RAYON_NUM_THREADS); an int gives
    /// this env its own dedicated pool of that many threads.
    #[new]
    #[pyo3(signature = (n, config=None, threads=None))]
    fn new(
        n: usize,
        config: Option<&Bound<'_, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("n must be >= 1"));
        }
        let cfg = parse_config(config)?;
        Ok(BalatroVecEnv {
            core: VecCore::new(n, cfg, threads).map_err(PyValueError::new_err)?,
            bufs: None,
            wi: Default::default(),
            experts: None,
        })
    }

    /// Expert strategy program (see `expert_py.rs`): the action arrays of
    /// `step_arrays` for every lane + `answered`, `rule`, `illegal` arrays.
    #[pyo3(signature = (params=None, kinds=None, active=None))]
    fn expert_actions<'py>(
        &mut self,
        py: Python<'py>,
        params: Option<&Bound<'py, PyAny>>,
        kinds: Option<&Bound<'py, PyAny>>,
        active: Option<PyReadonlyArray1<'py, u8>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        expert_py::py_expert_actions(py, &mut self.core, &mut self.experts, params, kinds, active)
    }

    /// Records (seed, loss digest, rule histogram) of games the expert finished.
    fn expert_take_records<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        expert_py::py_take_records(py, &mut self.experts)
    }

    /// set_rung_curriculum(specs, probs): seed a fraction of (auto-)resets from
    /// constructed rung START STATES (reverse curriculum). `specs` is a list of
    /// dicts, each: {kind:'hand'|'shop', jokers:[key,...], hand:[[rank,enh,suit]
    /// ...], consumables:[key,...] (R3: tarots to USE, e.g. c_chariot),
    /// deck:[[rank,enh,suit]...], shop_jokers:[key,...], ante:int|None,
    /// dollars:float, boss:str}. `probs[i]` is the probability an (auto-)reset
    /// draws rung i; the leftover mass (1 - sum) is a NORMAL reset. Pass [] to
    /// disable. Only start states change — reward stays outcome-only.
    #[pyo3(signature = (specs, probs))]
    fn set_rung_curriculum(
        &mut self,
        specs: &Bound<'_, PyList>,
        probs: Vec<f64>,
    ) -> PyResult<()> {
        if specs.len() != probs.len() {
            return Err(PyValueError::new_err(
                "specs and probs must have the same length",
            ));
        }
        let mut rungs = Vec::with_capacity(specs.len());
        for (i, item) in specs.iter().enumerate() {
            let d = item.downcast::<PyDict>().map_err(|_| {
                PyValueError::new_err("each rung spec must be a dict")
            })?;
            let kind = match get_opt::<String>(d, "kind")?.as_deref() {
                Some("hand") | None => RungKind::Hand,
                Some("shop") => RungKind::Shop,
                Some("start") => RungKind::Start,
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "rung kind must be 'hand', 'shop' or 'start', got {other:?}"
                    )))
                }
            };
            rungs.push(Rung {
                id: i as i32,
                kind,
                jokers: get_opt(d, "jokers")?.unwrap_or_default(),
                joker_pool: get_opt(d, "joker_pool")?.unwrap_or_default(),
                n_jokers: get_opt(d, "n_jokers")?.unwrap_or(0),
                hand: get_opt(d, "hand")?.unwrap_or_default(),
                consumables: get_opt(d, "consumables")?.unwrap_or_default(),
                levels: get_opt(d, "levels")?.unwrap_or_default(),
                wall: get_opt(d, "wall")?,
                deck: get_opt(d, "deck")?.unwrap_or_default(),
                shop_jokers: get_opt(d, "shop_jokers")?.unwrap_or_default(),
                ante: get_opt(d, "ante")?,
                win_ante: get_opt(d, "win_ante")?,
                dollars: get_opt(d, "dollars")?.unwrap_or(15.0),
                boss: get_opt(d, "boss")?.unwrap_or_else(|| "bl_ox".to_string()),
            });
        }
        let mut cum = Vec::with_capacity(probs.len());
        let mut acc = 0.0;
        for p in &probs {
            if *p < 0.0 {
                return Err(PyValueError::new_err("rung probs must be >= 0"));
            }
            acc += *p;
            cum.push(acc);
        }
        if acc > 1.0 + 1e-9 {
            return Err(PyValueError::new_err("rung probs must sum to <= 1"));
        }
        if let Some(slot) = self.core.slots.first() {
            crate::vecenv::check_rungs_against_goal(&slot.core.config, &rungs)
                .map_err(PyValueError::new_err)?;
        }
        self.core.rungs = rungs;
        self.core.rung_cum = cum;
        Ok(())
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.core.n()
    }

    /// set_curriculum(seeds, prob): over-sample `seeds` on auto-reset with
    /// probability `prob` (0..1). Pass [] or prob 0 to disable. Seeds are used
    /// verbatim (str) or mapped from int, same as reset().
    #[pyo3(signature = (seeds, prob))]
    fn set_curriculum(&mut self, seeds: Vec<String>, prob: f64) {
        self.core.curr_seeds = seeds;
        self.core.curr_prob = prob.clamp(0.0, 1.0);
        self.core.curr_idx = 0;
    }

    /// Resolve the reset seeds (int / str / None per env), advancing the auto
    /// counter exactly once per env.
    fn resolve_seeds<'py>(
        &mut self,
        seeds: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let n = self.core.n();
        let mut resolved: Vec<String> = Vec::with_capacity(n);
        if let Some(seq) = seeds.filter(|s| !s.is_none()) {
            let items: Vec<Bound<'py, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
            if items.len() != n {
                return Err(PyValueError::new_err(format!(
                    "expected {n} seeds, got {}",
                    items.len()
                )));
            }
            for it in &items {
                resolved.push(resolve_seed(Some(it), self.core.auto_seed)?);
                self.core.auto_seed += 1;
            }
        } else {
            for _ in 0..n {
                resolved.push(core::seed_from_int(self.core.auto_seed));
                self.core.auto_seed += 1;
            }
        }
        Ok(resolved)
    }

    /// reset(seeds=None) -> (obs_batch, mask_batch, infos).
    /// seeds: optional list (int or str per env).
    #[pyo3(signature = (seeds=None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>, Bound<'py, PyList>)> {
        let n = self.core.n();
        let resolved = self.resolve_seeds(seeds)?;
        let mut ov = ObsVecs::new(n);
        let ob = ov.ptrs();
        let core = &mut self.core;
        py.allow_threads(|| {
            core.reset_all_with(&resolved, |i, slot| {
                // SAFETY: slot i of every batch array is written by this worker only.
                let mut m = unsafe { ob.slot(i) };
                slot.core.fill_obs(&mut m);
            });
        });
        let infos = PyList::empty(py);
        for s in &self.core.slots {
            infos.append(info_to_py(py, &s.core, None)?)?;
        }
        let ms: Vec<Masks> =
            self.core.slots.iter().map(|s| s.masks.obs_space(s.core.hand_perm())).collect();
        let masks = stack_masks(py, n, ms.iter())?;
        Ok((ov.into_py(py, n)?, masks, infos))
    }

    /// step(actions) -> (obs, rewards, terminated, truncated, mask, infos).
    /// Terminated/truncated envs auto-reset; the returned obs is the reset
    /// obs and info carries final_ante / final_won / reset_seed.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyDict>,
        Bound<'py, PyList>,
    )> {
        let n = self.core.n();
        let items: Vec<Bound<'py, PyAny>> = actions.try_iter()?.collect::<PyResult<_>>()?;
        if items.len() != n {
            return Err(PyValueError::new_err(format!(
                "expected {n} actions, got {}",
                items.len()
            )));
        }
        let decoded: Vec<(Action, bool)> = items
            .iter()
            .map(|it| decode_action(it))
            .collect::<PyResult<_>>()?;
        // Next auto-reset seed plan + rung choice per env, drawn sequentially
        // so the curriculum rotation and RNG are race-free.
        self.core.plan_step();
        let mut ov = ObsVecs::new(n);
        let ob = ov.ptrs();
        {
            let core = &mut self.core;
            py.allow_threads(|| {
                core.par_slots(|i, slot, plan, rung, ctx| {
                    let (act, window) = &decoded[i];
                    let r = if *window {
                        let real = slot.core.action_from_window(act.clone());
                        step_slot(slot, &real, plan, rung, ctx)
                    } else {
                        step_slot(slot, act, plan, rung, ctx)
                    };
                    // SAFETY: slot i of every batch array is written by this worker only.
                    let mut m = unsafe { ob.slot(i) };
                    slot.core.fill_obs(&mut m);
                    slot.last = Some(r);
                });
            });
            core.wall_commit();
        }
        // Surface the first error (illegal action) after the parallel pass.
        for s in &self.core.slots {
            if let Some(Err(msg)) = &s.last {
                return Err(IllegalActionError::new_err(msg.clone()));
            }
        }
        let mut rewards = Vec::with_capacity(n);
        let mut term = Vec::with_capacity(n);
        let mut trunc = Vec::with_capacity(n);
        let infos = PyList::empty(py);
        for i in 0..n {
            let res: StepRes = self.core.slots[i]
                .last
                .take()
                .expect("every env stepped")
                .expect("errors handled above");
            rewards.push(res.out.reward);
            term.push(res.out.terminated);
            trunc.push(res.out.truncated);
            let slot = &self.core.slots[i];
            let info = info_to_py(py, &slot.core, Some(&res.out))?;
            if let Some((_played, reset_seed)) = &slot.fin {
                info.set_item("final_ante", res.final_ante)?;
                info.set_item("final_won", res.final_won)?;
                info.set_item("final_rung", res.final_rung)?;
                info.set_item("final_goal", res.final_goal)?;
                info.set_item("final_goal_reached", res.final_goal_reached)?;
                info.set_item("final_challenge", res.final_challenge)?;
                if self.core.wall.is_some() {
                    info.set_item("final_restart", res.final_restart)?;
                    info.set_item("final_stake", res.final_stake)?;
                }
                if slot.core.config.build.is_some() {
                    for (k, v) in BUILD_FIN_KEYS.iter().zip(res.final_build) {
                        info.set_item(*k, v)?;
                    }
                    info.set_item("final_type_plays", slot.build_fin.to_vec())?;
                }
                info.set_item("reset_seed", reset_seed)?;
            }
            infos.append(info)?;
        }
        let ms: Vec<Masks> =
            self.core.slots.iter().map(|s| s.masks.obs_space(s.core.hand_perm())).collect();
        let masks = stack_masks(py, n, ms.iter())?;
        Ok((
            ov.into_py(py, n)?,
            rewards.into_pyarray(py).into_any(),
            term.into_pyarray(py).into_any(),
            trunc.into_pyarray(py).into_any(),
            masks,
            infos,
        ))
    }

    /// Legal actions for env `i` (debug).
    fn legal_actions<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyList>> {
        if i >= self.core.n() {
            return Err(PyValueError::new_err("env index out of range"));
        }
        let list = PyList::empty(py);
        for a in self.core.slots[i].core.legal_actions() {
            list.append(encode_action(py, &a)?)?;
        }
        Ok(list)
    }

    // ------------------------------------------------------------------
    // Lean array API
    // ------------------------------------------------------------------

    /// bind_buffers(buffers=None): choose the persistent output buffers.
    ///
    /// `buffers` maps any of "obs_f" f32 [N,OBS_F], "obs_i" i64 [N,OBS_I],
    /// "mask_b" u8 [N,MASK_B], "mask_i" i32 [N,MASK_I], "reward" f32 [N],
    /// "terminated"/"truncated"/"blind_cleared"/"fallback"/"final_won"/
    /// "final_goal_reached" u8 [N], "final_ante"/"final_rung"/"final_goal" i32 [N] to numpy arrays (C-contiguous,
    /// writeable, exact dtype/shape, mutually non-overlapping, e.g. numpy views
    /// of pinned torch tensors). Omitted keys get fresh Rust-allocated arrays.
    /// The env keeps a reference to every buffer; the caller must not resize or
    /// free their storage, nor read/write them from another thread, while a
    /// step_arrays / reset_arrays call is running (that call releases the GIL).
    /// Calling this replaces the previous binding. Returns the dict of
    /// buffers now in use.
    #[pyo3(signature = (buffers=None))]
    fn bind_buffers<'py>(
        &mut self,
        py: Python<'py>,
        buffers: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = BufSet::build(py, self.core.n(), buffers)?;
        let d = b.to_dict(py)?;
        self.bufs = Some(b);
        Ok(d)
    }

    /// The buffers currently in use (allocating Rust-owned defaults on first
    /// call): dict name -> numpy array (zero-copy; mutated in place by every
    /// step_arrays / reset_arrays call).
    fn buffers<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.bufs.is_none() {
            self.bufs = Some(BufSet::build(py, self.core.n(), None)?);
        }
        self.bufs.as_ref().unwrap().to_dict(py)
    }

    /// step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt) -> n_finished.
    ///
    /// int64 numpy arrays of shape [N], [N], [N], [N,3], [N] with the
    /// semantics of `policy.actions_to_dicts` + `train_v2.fill_fallbacks`
    /// (a_type < 0: execute the env's first legal action and set
    /// `fallback[i]`). Obs/masks/outputs land in the bound buffers; finished
    /// envs have already auto-reset (their obs row is the new episode's).
    fn step_arrays<'py>(
        &mut self,
        py: Python<'py>,
        a_type: PyReadonlyArray1<'py, i64>,
        a_sub: PyReadonlyArray1<'py, i64>,
        a_ptr: PyReadonlyArray1<'py, i64>,
        a_tgt: PyReadonlyArray2<'py, i64>,
        a_ntgt: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<usize> {
        let n = self.core.n();
        if self.bufs.is_none() {
            self.bufs = Some(BufSet::build(py, n, None)?);
        }
        let nc = |name: &'static str| {
            move |_| PyValueError::new_err(format!("{name} must be C-contiguous"))
        };
        let (t, s, p, g, k) = (
            a_type.as_slice().map_err(nc("a_type"))?,
            a_sub.as_slice().map_err(nc("a_sub"))?,
            a_ptr.as_slice().map_err(nc("a_ptr"))?,
            a_tgt.as_slice().map_err(nc("a_tgt"))?,
            a_ntgt.as_slice().map_err(nc("a_ntgt"))?,
        );
        if t.len() != n || s.len() != n || p.len() != n || k.len() != n || g.len() != n * MAX_TGT {
            return Err(PyValueError::new_err(format!(
                "expected shapes [{n}], [{n}], [{n}], [{n},{MAX_TGT}], [{n}]"
            )));
        }
        let act = ActionsIn {
            a_type: t,
            a_sub: s,
            a_ptr: p,
            a_tgt: g,
            a_ntgt: k,
        };
        validate_actions(&act, n).map_err(|e| match e {
            ActionError::Reserved(m) => IllegalActionError::new_err(m),
            ActionError::Value(m) => PyValueError::new_err(m),
        })?;
        self.bufs.as_ref().unwrap().check_inputs_disjoint(
            py,
            &[("a_type", t), ("a_sub", s), ("a_ptr", p), ("a_tgt", g), ("a_ntgt", k)],
        )?;
        let guards = self.bufs.as_ref().unwrap().lock(py, n)?;
        let ptrs = guards.ptrs;
        let core = &mut self.core;
        let res = py.allow_threads(|| core.step_arrays(&act, &ptrs));
        drop(guards);
        res.map_err(|e| match e {
            StepError::Illegal { env, msg } => {
                IllegalActionError::new_err(format!("env {env}: {msg}"))
            }
        })
    }

    /// reset_arrays(seeds=None): reset every env (seeds: per-env int/str, or
    /// None for the auto counter) and write obs/masks into the bound buffers
    /// (per-env outputs are neutral: reward 0, flags 0).
    #[pyo3(signature = (seeds=None))]
    fn reset_arrays<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        let n = self.core.n();
        let resolved = self.resolve_seeds(seeds)?;
        if self.bufs.is_none() {
            self.bufs = Some(BufSet::build(py, n, None)?);
        }
        let guards = self.bufs.as_ref().unwrap().lock(py, n)?;
        let ptrs = guards.ptrs;
        let core = &mut self.core;
        py.allow_threads(|| core.reset_arrays(&resolved, &ptrs));
        drop(guards);
        Ok(())
    }

    /// Envs that finished during the LAST step_arrays/step call as a list of
    /// `(env_index, seed_it_played, seed_it_was_reset_to)` (empty after a
    /// reset). Only finished envs appear, so this costs nothing per step for
    /// the others. Feeds the hard-seed curriculum / progress bookkeeping.
    fn take_finished(&mut self) -> Vec<(usize, String, String)> {
        let v = self.core.finished();
        for s in &mut self.core.slots {
            s.fin = None;
        }
        v
    }

    /// Enable / disable the cheap per-phase timers of `step_arrays`
    /// (`Instant` pairs around decode / engine step / auto-reset / obs+mask
    /// write; ~4 clock reads per env-step when on, zero cost when off).
    fn profile(&mut self, enable: bool) {
        self.core.profile = enable;
    }

    /// Phase timers accumulated since the last call (when `profile(True)`):
    /// dict of ns totals. `plan_ns` (sequential seed/rung pre-pass) and
    /// `wall_ns` (parallel region incl. rayon fork/join) are wall-clock;
    /// `decode_ns`, `step_ns`, `reset_ns`, `write_ns` are summed CPU time over
    /// all env-steps (divide by `env_steps` for us/env-step).
    #[pyo3(signature = (clear=true))]
    fn profile_stats<'py>(&mut self, py: Python<'py>, clear: bool) -> PyResult<Bound<'py, PyDict>> {
        let s = self.core.take_prof(clear);
        let d = PyDict::new(py);
        d.set_item("env_steps", s.env_steps)?;
        d.set_item("plan_ns", s.plan_ns)?;
        d.set_item("wall_ns", s.wall_ns)?;
        d.set_item("decode_ns", s.decode_ns)?;
        d.set_item("step_ns", s.step_ns)?;
        d.set_item("reset_ns", s.reset_ns)?;
        d.set_item("write_ns", s.write_ns)?;
        Ok(d)
    }

    /// Tactician statistics summed over all envs (flat list of `TS_LEN`
    /// counters, layout `core::TS_*`: `[hands_left 0..=5][discards_left 0..=5]
    /// [12 fields]`); empty when no tactician is configured. `clear=True`
    /// zeroes the per-env counters.
    #[pyo3(signature = (clear=true))]
    fn tactics_stats(&mut self, clear: bool) -> Vec<u64> {
        let mut tot = vec![0u64; if self.core.slots.iter().any(|s| s.core.tac.is_some()) { crate::core::TS_LEN } else { 0 }];
        for s in &mut self.core.slots {
            for (t, x) in tot.iter_mut().zip(s.core.tac_stats.iter()) {
                *t += *x;
            }
            if clear {
                s.core.tac_stats.iter_mut().for_each(|x| *x = 0);
            }
        }
        tot
    }

    /// Per lane, the state of the episode it is playing NOW (after the last step / reset):
    /// dict of int32 arrays `ante`, `stake`, `restart` (the ante the episode was restored at by
    /// wall starts, 0 = a full game) and `goal_reached` (0 / 1). For row bookkeeping (which
    /// stakes / antes the collected samples come from); a few ns per lane.
    fn lane_progress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.core.slots;
        let d = PyDict::new(py);
        d.set_item("ante", s.iter().map(|x| x.core.game.ante).collect::<Vec<i32>>().into_pyarray(py))?;
        d.set_item("stake", s.iter().map(|x| x.core.game.stake as i32).collect::<Vec<i32>>().into_pyarray(py))?;
        d.set_item("restart", s.iter().map(|x| x.ws.origin).collect::<Vec<i32>>().into_pyarray(py))?;
        d.set_item(
            "goal_reached",
            s.iter().map(|x| x.core.goal_reached as i32).collect::<Vec<i32>>().into_pyarray(py),
        )?;
        Ok(d)
    }

    /// Wall starts (docs/WALL_STARTS.md): `None` without the key, else a dict: `size` (snapshots
    /// in the ring), `cap`, `taken` / `restored` (totals over the env's life), `by_ante` /
    /// `by_stake` (dicts: snapshots in the ring per ante / stake).
    fn wall_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(w) = &self.core.wall else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("size", w.ring.len())?;
        d.set_item("cap", w.cfg.cap)?;
        d.set_item("taken", w.taken)?;
        d.set_item("restored", w.restored)?;
        let by_ante = PyDict::new(py);
        let by_stake = PyDict::new(py);
        for e in &w.ring {
            let a: usize = by_ante.get_item(e.ante)?.map(|x| x.extract()).transpose()?.unwrap_or(0);
            by_ante.set_item(e.ante, a + 1)?;
            let s: usize = by_stake.get_item(e.stake)?.map(|x| x.extract()).transpose()?.unwrap_or(0);
            by_stake.set_item(e.stake, s + 1)?;
        }
        d.set_item("by_ante", by_ante)?;
        d.set_item("by_stake", by_stake)?;
        Ok(Some(d))
    }

    /// The seed each env is currently playing (list of N strings).
    fn current_seeds(&self) -> Vec<String> {
        self.core.slots.iter().map(|s| s.core.seed.clone()).collect()
    }

    /// Build goals (docs/BUILD_GOALS.md): per lane, the goal of the episode it plays NOW (int32
    /// codes, 0 = none, k = `env_spec()["BUILD_GOALS"][k]`).
    fn build_goals<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<i32>> {
        self.core.slots.iter().map(|s| s.core.bs.cur as i32).collect::<Vec<i32>>().into_pyarray(py)
    }

    /// Build goals: plays per scored hand type (int32 [N, 12], `HAND_TYPES` order) of the last
    /// episode each lane finished (counted only with the keys; rows of lanes that never finished
    /// are zero).
    fn finished_type_plays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<i32>>> {
        let n = self.core.n();
        let v: Vec<i32> = self.core.slots.iter().flat_map(|s| s.build_fin.iter().map(|&x| x as i32)).collect();
        Ok(v.into_pyarray(py).reshape([n, 12])?)
    }

    /// set_build_goals(lanes, goals): make goal `goals[k]` (code or name) the current goal of lane
    /// `lanes[k]` (needs the build-goal keys; counted as a switch when it changes the goal). The
    /// lanes' obs / mask rows in the bound buffers are rewritten; nothing else (rewards, flags,
    /// final_*) changes. Used by `evalkit --build-goal auto` at the decision points.
    fn set_build_goals(&mut self, py: Python<'_>, lanes: Vec<usize>, goals: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.core.n();
        let items: Vec<Bound<'_, PyAny>> = goals.try_iter()?.collect::<PyResult<_>>()?;
        if items.len() != lanes.len() {
            return Err(PyValueError::new_err("lanes and goals must have the same length"));
        }
        let mut codes = Vec::with_capacity(items.len());
        for it in &items {
            let c = match it.extract::<i64>() {
                Ok(c) if (0..crate::build::BUILD_NAMES.len() as i64).contains(&c) => c as u8,
                Ok(c) => return Err(PyValueError::new_err(format!("build goal code {c} out of range"))),
                Err(_) => build_code_or_err(&it.extract::<String>()?)?,
            };
            codes.push(c);
        }
        let mut seen = vec![false; n];
        for &l in &lanes {
            if l >= n || seen[l] {
                return Err(PyValueError::new_err(format!("lane {l} out of range or listed twice")));
            }
            seen[l] = true;
            if self.core.slots[l].core.config.build.is_none() {
                return Err(PyValueError::new_err(
                    "set_build_goals needs the build-goal keys in the env config (e.g. build_goal = none)",
                ));
            }
        }
        if self.bufs.is_none() {
            self.bufs = Some(BufSet::build(py, n, None)?);
        }
        let guards = self.bufs.as_ref().unwrap().lock(py, n)?;
        let ptrs = guards.ptrs;
        for (&l, &c) in lanes.iter().zip(&codes) {
            let slot = &mut self.core.slots[l];
            slot.core.set_build(c);
            // a goal set from outside makes the episode a goal game (not a plain one)
            slot.core.bs.plain &= c == 0;
            slot.masks = slot.core.masks();
            // SAFETY: single-threaded here; the guards hold the buffers.
            unsafe { ptrs.write_obs_masks(l, slot) };
        }
        drop(guards);
        Ok(())
    }

    // ---- what-if lanes (whatif.rs, docs/SHOP_ORACLE.md) ------------------

    /// snapshot(lane) -> handle: copy of the lane's whole env state.
    fn snapshot(&mut self, lane: usize) -> PyResult<u64> {
        whatif::py::snapshot(self, lane)
    }

    /// free_snapshots(handles): drop snapshots (unknown handles are ignored).
    fn free_snapshots(&mut self, handles: Vec<u64>) {
        self.wi.free(&handles)
    }

    fn clear_snapshots(&mut self) {
        self.wi.clear()
    }

    #[getter]
    fn num_snapshots(&self) -> usize {
        self.wi.len()
    }

    /// restore(lanes, handles, world_seeds=None): lanes[k] becomes a clone of
    /// snapshot handles[k], re-sampled into fair world world_seeds[k] when
    /// given; obs / masks (neutral outputs) land in the bound buffers.
    #[pyo3(signature = (lanes, handles, world_seeds=None))]
    fn restore(
        &mut self,
        py: Python<'_>,
        lanes: Vec<usize>,
        handles: Vec<u64>,
        world_seeds: Option<Vec<u64>>,
    ) -> PyResult<()> {
        whatif::py::restore(self, py, lanes, handles, world_seeds)
    }

    /// set_hold(lanes, hold=True): held lanes never auto-reset (see whatif.rs).
    #[pyo3(signature = (lanes, hold=true))]
    fn set_hold(&mut self, lanes: Vec<usize>, hold: bool) -> PyResult<()> {
        whatif::py::set_hold(self, lanes, hold)
    }

    /// Per lane: held and its game ended (waiting for a restore).
    fn held_done(&self) -> Vec<bool> {
        whatif::held_done(&self.core)
    }

    /// Facts about lane `lane` (ante, round, state, dollars, blind_states, ...).
    fn lane_info<'py>(&self, py: Python<'py>, lane: usize) -> PyResult<Bound<'py, PyDict>> {
        whatif::py::lane_info(self, py, lane)
    }
}

// ---------------------------------------------------------------------------
// Module-level tables
// ---------------------------------------------------------------------------

#[pyfunction]
fn catalog_keys() -> Vec<String> {
    catalog::catalog().keys.iter().map(|s| s.to_string()).collect()
}

#[pyfunction]
fn catalog_names() -> Vec<String> {
    catalog::catalog().names.iter().map(|s| s.to_string()).collect()
}

#[pyfunction]
fn catalog_id(key: &str) -> i64 {
    catalog::catalog().id(key)
}

/// The 45 unlockable joker keys (content.rs `unlocked == false`, in `order`
/// order) — the domain-randomization axis and the global-vector availability
/// bitmask order (spec::G_UNLOCK_MASK). `unlock_keys` in info gives the subset
/// live this episode.
#[pyfunction]
fn unlockable_keys() -> Vec<String> {
    catalog::unlockable_joker_keys()
        .iter()
        .map(|s| s.to_string())
        .collect()
}

#[pyfunction]
fn blind_keys() -> Vec<String> {
    catalog::blind_keys().iter().map(|s| s.to_string()).collect()
}

#[pyfunction]
fn tag_keys() -> Vec<String> {
    catalog::tag_keys().iter().map(|s| s.to_string()).collect()
}

/// The stake (1..=8) an episode with this seed gets under `stake_mix` weights
/// (same draw as the env's reset), for per-stake bookkeeping in Python.
#[pyfunction]
fn mix_stake(seed: &str, weights: Vec<f64>) -> PyResult<u8> {
    if weights.len() != 8 || weights.iter().any(|x| !(*x >= 0.0)) || weights.iter().sum::<f64>() <= 0.0 {
        return Err(PyValueError::new_err("weights must be 8 non-negative numbers, not all zero"));
    }
    Ok(1 + crate::core::mix_choice(seed, crate::core::MIX_SALT_STAKE, &weights) as u8)
}

/// The goal ante an episode with this seed gets under `goal_ante_mix` (same
/// draw as the env's reset; `mix` as the config key accepts it).
#[pyfunction]
fn mix_goal(seed: &str, mix: &Bound<'_, PyAny>) -> PyResult<i32> {
    match parse_goal_mix(mix)? {
        Some(m) => Ok(crate::core::mix_goal(seed, &m)),
        None => Err(PyValueError::new_err("goal mix is empty")),
    }
}

/// The deck index (into `content::BACKS`, 0 = Red) an episode with this seed
/// gets under `deck_mix` weights given as a 15-long list.
#[pyfunction]
fn mix_deck(seed: &str, weights: Vec<f64>) -> PyResult<u8> {
    if weights.len() != 15 || weights.iter().any(|x| !(*x >= 0.0)) || weights.iter().sum::<f64>() <= 0.0 {
        return Err(PyValueError::new_err("weights must be 15 non-negative numbers, not all zero"));
    }
    Ok(crate::core::mix_choice(seed, crate::core::MIX_SALT_DECK, &weights) as u8)
}

/// The start kit an episode with this `seed` gets under a `start_kit` config
/// (the same draw as the env's reset; `deck` = the episode's deck, which caps
/// the sampled counts to a legal start), as a dict in the explicit form, or
/// `None` for a plain start. For labelling episodes in tools and logs.
#[pyfunction]
#[pyo3(signature = (seed, start_kit, deck=None))]
fn start_kit_for_seed<'py>(
    py: Python<'py>,
    seed: &str,
    start_kit: &Bound<'py, PyAny>,
    deck: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let cfg = parse_start_kit(start_kit)?;
    let deck = deck_index(deck)?;
    match cfg.and_then(|c| c.kit_for(seed, deck)) {
        Some(k) => Ok(Some(kit_to_py(py, &k)?)),
        None => Ok(None),
    }
}

/// The start kit the episode with this `seed` gets under a whole env config
/// dict (the stake / deck the config draws for the seed included: a
/// `deck_mix` decides which deck's slots cap the sampled counts), exactly what
/// `reset` builds. `None` = plain start.
#[pyfunction]
fn episode_kit<'py>(
    py: Python<'py>,
    seed: &str,
    config: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let cfg = parse_config(Some(config))?;
    if cfg.challenge_for(seed).is_some() {
        // A challenge episode brings its own kit and ignores `start_kit` (see `EnvCore::reset`).
        return Ok(None);
    }
    let deck = match &cfg.deck_mix {
        Some(w) => crate::core::mix_choice(seed, crate::core::MIX_SALT_DECK, w) as u8,
        None => cfg.deck,
    };
    match cfg.start_kit.and_then(|c| c.kit_for(seed, deck)) {
        Some(k) => Ok(Some(kit_to_py(py, &k)?)),
        None => Ok(None),
    }
}

/// The challenge an episode with this `seed` plays under a whole env config dict (`challenge` or the
/// `challenge_mix` draw: the same function as the env's reset), as the challenge id, or `None` for a
/// plain episode. For labelling episodes in tools and logs.
#[pyfunction]
fn episode_challenge(seed: &str, config: &Bound<'_, PyDict>) -> PyResult<Option<String>> {
    let cfg = parse_config(Some(config))?;
    Ok(cfg
        .challenge_for(seed)
        .map(|c| balatro_engine::challenge::CHALLENGES[c as usize].id.to_string()))
}

/// Every kit-able item with the facts the audit tool reports: jokers (rarity,
/// cost), vouchers (cost, the tier-1 it requires), consumables (set, cost).
#[pyfunction]
fn kit_items(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use balatro_engine::content;
    let out = PyDict::new(py);
    let section = |name: &str, protos: &[&'static [content::CenterProto]]| -> PyResult<()> {
        let list = PyList::empty(py);
        for set in protos {
            for c in set.iter() {
                let d = PyDict::new(py);
                d.set_item("key", c.key)?;
                d.set_item("name", c.name)?;
                d.set_item("set", c.set)?;
                d.set_item("rarity", c.rarity)?;
                d.set_item("cost", c.cost)?;
                d.set_item("requires", balatro_engine::start_kit::voucher_requires(c.key))?;
                d.set_item("eternal_compat", c.eternal_compat)?;
                list.append(d)?;
            }
        }
        out.set_item(name, list)
    };
    section("jokers", &[content::JOKERS])?;
    section("vouchers", &[content::VOUCHERS])?;
    section("consumables", &[content::TAROTS, content::PLANETS, content::SPECTRALS])?;
    Ok(out)
}

fn fields_to_py<'py>(
    py: Python<'py>,
    fields: &[packed::FieldSpec],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for f in fields {
        let e = PyDict::new(py);
        e.set_item("offset", f.offset)?;
        e.set_item("len", f.len)?;
        e.set_item("shape", f.shape.to_vec())?;
        d.set_item(f.name, e)?;
    }
    Ok(d)
}

/// Layout of the packed array API (`BalatroVecEnv.step_arrays`): totals, dtypes
/// and, per buffer family, an insertion-ordered {name: {offset, len, shape}}.
fn packed_spec(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use crate::packed::*;
    let d = PyDict::new(py);
    d.set_item("OBS_F", OBS_F)?;
    d.set_item("OBS_F_V3", OBS_F_V3)?;
    d.set_item("OBS_I", OBS_I)?;
    d.set_item("MASK_B", MASK_B)?;
    d.set_item("MASK_I", MASK_I)?;
    d.set_item("MAX_TGT", MAX_TGT)?;
    d.set_item("N_SUBSETS", subsets::N_SUBSETS)?;
    d.set_item("N_SUBSETS_BASE", subsets::N_SUBSETS_BASE)?;
    d.set_item("HAND_WINDOW", crate::spec::HAND_WINDOW)?;
    d.set_item("BASE_WINDOW", crate::spec::BASE_WINDOW)?;
    d.set_item("obs_f", fields_to_py(py, &OBS_F_FIELDS)?)?;
    d.set_item("obs_i", fields_to_py(py, &OBS_I_FIELDS)?)?;
    d.set_item("mask_b", fields_to_py(py, &MASK_B_FIELDS)?)?;
    d.set_item("mask_i", fields_to_py(py, &MASK_I_FIELDS)?)?;
    let dt = PyDict::new(py);
    dt.set_item("obs_f", "float32")?;
    dt.set_item("obs_i", "int64")?;
    dt.set_item("mask_b", "uint8")?;
    dt.set_item("mask_i", "int32")?;
    for (k, v) in PER_ENV_OUTPUTS {
        dt.set_item(k, v)?;
    }
    d.set_item("dtypes", dt)?;
    d.set_item(
        "per_env",
        PER_ENV_OUTPUTS.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
    )?;
    Ok(d)
}

/// The play/discard subsets of `a_sub` (tuples of window slots; the nested table).
#[pyfunction]
fn subsets_table() -> Vec<Vec<usize>> {
    subsets::table().iter().map(|s| s.to_vec()).collect()
}

/// Static layout constants (shapes, action types, feature columns).
#[pyfunction]
fn env_spec(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use crate::spec::*;
    let d = PyDict::new(py);
    d.set_item("MAX_HAND", MAX_HAND)?;
    d.set_item("MAX_JOKERS", MAX_JOKERS)?;
    d.set_item("MAX_CONS", MAX_CONS)?;
    d.set_item("MAX_SHOP_CARDS", MAX_SHOP_CARDS)?;
    d.set_item("N_SHOP", N_SHOP)?;
    d.set_item("SHOP_VOUCHER_ROW", SHOP_VOUCHER_ROW)?;
    d.set_item("SHOP_PACK_ROW0", SHOP_PACK_ROW0)?;
    d.set_item("N_PACKS", N_PACKS)?;
    d.set_item("MAX_PACK", MAX_PACK)?;
    d.set_item("F_CARD", F_CARD)?;
    d.set_item("F_JOKER", F_JOKER)?;
    d.set_item("F_CONS", F_CONS)?;
    d.set_item("F_SHOP", F_SHOP)?;
    d.set_item("F_CE", F_CE)?;
    d.set_item("DECK_REMAINING", DECK_REMAINING)?;
    d.set_item("DECK_AUX", DECK_AUX)?;
    d.set_item("MAX_DECK_MODS", MAX_DECK_MODS)?;
    d.set_item("GLOBAL_LEN", GLOBAL_LEN)?;
    d.set_item("GLOBAL_IDS_LEN", GLOBAL_IDS_LEN)?;
    d.set_item("N_ACTION_TYPES", N_ACTION_TYPES)?;
    // Unlock-availability observable (global-vector slice) + a card column
    // smoke needs to detect face-down tokens.
    d.set_item("N_UNLOCKABLE", N_UNLOCKABLE)?;
    d.set_item("G_UNLOCK_MASK", G_UNLOCK_MASK)?;
    // Goal-horizon columns of the global vector: ante / goal, goal / 8.
    d.set_item("G_ANTE", G_ANTE)?;
    d.set_item("G_WIN_ANTE", G_WIN_ANTE)?;
    d.set_item("G_UNLOCK_FRACTION", G_UNLOCK_FRACTION)?;
    // Selected-deck (Back) one-hot slice in the global vector.
    d.set_item("G_DECK_ID", G_DECK_ID)?;
    d.set_item("G_DECK_ID_LEN", G_DECK_ID_LEN)?;
    // The 20 challenges, in the order of `G.CHALLENGES` (the index of `info["challenge_index"]`,
    // `final_challenge` and the integer form of the `challenge` config key).
    d.set_item(
        "CHALLENGE_IDS",
        balatro_engine::challenge::CHALLENGES.iter().map(|c| c.id).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "CHALLENGE_NAMES",
        balatro_engine::challenge::CHALLENGES.iter().map(|c| c.name).collect::<Vec<_>>(),
    )?;
    d.set_item("C_FACE_DOWN", C_FACE_DOWN)?;
    d.set_item("C_RANK", C_RANK)?;
    d.set_item("CATALOG_SIZE", catalog::catalog().len())?;
    d.set_item("N_BLINDS", balatro_engine::content::BLINDS.len())?;
    d.set_item("PACKED", packed_spec(py)?)?;
    // Build goals (docs/BUILD_GOALS.md): names by goal code, width of the `g_build` field.
    d.set_item("BUILD_GOALS", crate::build::BUILD_NAMES.to_vec())?;
    d.set_item("G_BUILD_LEN", G_BUILD_LEN)?;
    // obs v4 (appended fields; docs in engine-py/README.md)
    d.set_item("N_SUB", N_SUB)?;
    d.set_item("N_SUB_BASE", N_SUB_BASE)?;
    d.set_item("HAND_WINDOW", HAND_WINDOW)?;
    d.set_item("BASE_WINDOW", BASE_WINDOW)?;
    d.set_item("F_SUB_PLAY", F_SUB_PLAY)?;
    d.set_item("G_PV_LEN", G_PV_LEN)?;
    d.set_item("F_SHOP_X", F_SHOP_X)?;
    d.set_item("F_JOKER_X", F_JOKER_X)?;
    d.set_item("G_X_LEN", G_X_LEN)?;
    // env revision 5 (docs in engine-py/README.md, "Env revision 5")
    d.set_item("G_R5_LEN", G_R5_LEN)?;
    d.set_item("R5T_ROWS", R5T_ROWS)?;
    d.set_item("MAX_DECK_MODS_X", MAX_DECK_MODS_X)?;
    d.set_item("N_UNLOCKABLE_VOUCHERS", N_UNLOCKABLE_VOUCHERS)?;
    d.set_item("N_DISCOVERABLE_TAGS", N_DISCOVERABLE_TAGS)?;
    d.set_item("UNLOCKABLE_VOUCHER_KEYS", catalog::unlockable_voucher_keys().to_vec())?;
    d.set_item("DISCOVERABLE_TAG_CENTERS", catalog::discoverable_tag_centers())?;
    d.set_item("A_REROLL_BOSS", A_REROLL_BOSS)?;
    // env revision 5, reach and capacity (README "Env revision 5: reach and capacity")
    d.set_item("A_REACH", A_REACH)?;
    d.set_item("REACH_MAX", REACH_MAX)?;
    let x5 = PyDict::new(py);
    for (k, v) in [
        ("MAX_HAND", MAX_HAND_R5),
        ("MAX_JOKERS", MAX_JOKERS_R5),
        ("MAX_CONS", MAX_CONS_R5),
        ("MAX_EXTRA_VOUCHERS", MAX_EXTRA_VOUCHERS_R5),
        ("HAND_X5", HAND_X5),
        ("JOK_X5", JOK_X5),
        ("CONS_X5", CONS_X5),
        ("VOUCH_X5", VOUCH_X5),
        ("N_EXTRA_VOUCHER_ROWS", N_EXTRA_VOUCHER_ROWS),
        ("F_JOKER_X", F_JOKER_X),
        ("X5_LEN", X5_LEN),
        ("X5_ID_LEN", X5_ID_LEN),
        ("MASK_X5_LEN", MASK_X5_LEN),
        ("HAND", X5_HAND),
        ("JOKERS", X5_JOKERS),
        ("JOKERS_X", X5_JOKERS_X),
        ("CONS", X5_CONS),
        ("SHOP", X5_SHOP),
        ("G", X5_G),
        ("G_LEN", X5_G_LEN),
        ("G_REACH_LEFT", X5G_REACH_LEFT),
        ("G_OUTSIDE", X5G_OUTSIDE),
        ("G_CLIP_HAND", X5G_CLIP_HAND),
        ("G_CLIP_JOKERS", X5G_CLIP_JOKERS),
        ("G_CLIP_CONS", X5G_CLIP_CONS),
        ("G_CLIP_VOUCHERS", X5G_CLIP_VOUCHERS),
        ("ID_JOKERS", X5I_JOKERS),
        ("ID_CONS", X5I_CONS),
        ("ID_SHOP", X5I_SHOP),
        ("M_CARD", MX5_CARD),
        ("M_FORCED", MX5_FORCED),
        ("M_JOKER_SELL", MX5_JOKER_SELL),
        ("M_JOKER_MOVE", MX5_JOKER_MOVE),
        ("M_CONS_SELL", MX5_CONS_SELL),
        ("M_CONS_USE", MX5_CONS_USE),
        ("M_SHOP_BUY", MX5_SHOP_BUY),
    ] {
        x5.set_item(k, v)?;
    }
    d.set_item("X5", x5)?;
    let r5 = PyDict::new(py);
    for (k, v) in [
        ("VOUCHER_UNLOCK", R5_VOUCHER_UNLOCK),
        ("TAG_DISCOVERED", R5_TAG_DISCOVERED),
        ("OWN_DIRECTORS", R5_OWN_DIRECTORS),
        ("OWN_RETCON", R5_OWN_RETCON),
        ("BOSS_REROLLED", R5_BOSS_REROLLED),
        ("BOSS_REROLL_AVAIL", R5_BOSS_REROLL_AVAIL),
        ("ORBITAL_SMALL", R5_ORBITAL_SMALL),
        ("ORBITAL_BIG", R5_ORBITAL_BIG),
        ("DECK_MODS_TOTAL", R5_DECK_MODS_TOTAL),
        ("DECK_MODS_OVERFLOW", R5_DECK_MODS_OVERFLOW),
        ("DISCARD_REMAINING", R5_DISCARD_REMAINING),
        ("DISCARD_AUX", R5_DISCARD_AUX),
        ("TOK_SHOP0", R5T_SHOP0),
        ("TOK_DECK_X0", R5T_DECK_X0),
        ("SX_TODO_HAND", SX_TODO_HAND),
    ] {
        r5.set_item(k, v)?;
    }
    d.set_item("R5", r5)?;
    d.set_item("MODELED_SKIP_TAGS", crate::core::MODELED_SKIP_TAGS.to_vec())?;
    d.set_item("N_TAGS", balatro_engine::content::TAGS.len())?;
    d.set_item(
        "ACTION_TYPES",
        vec![
            "select_blind",
            "skip_blind",
            "play",
            "discard",
            "sell_joker",
            "sell_consumable",
            "use_consumable",
            "move_joker",
            "buy",
            "buy_and_use",
            "reroll",
            "open_pack",
            "pick_pack_card",
            "skip_pack",
            "cash_out",
            "end_shop",
            "rearrange_hand(reserved)",
            "reroll_boss",
            "reach",
        ],
    )?;
    Ok(d)
}

#[pymodule]
fn balatro_env(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BalatroEnv>()?;
    m.add_class::<BalatroVecEnv>()?;
    m.add_class::<BalatroState>()?;
    m.add_function(wrap_pyfunction!(catalog_keys, m)?)?;
    m.add_function(wrap_pyfunction!(catalog_names, m)?)?;
    m.add_function(wrap_pyfunction!(catalog_id, m)?)?;
    m.add_function(wrap_pyfunction!(unlockable_keys, m)?)?;
    m.add_function(wrap_pyfunction!(blind_keys, m)?)?;
    m.add_function(wrap_pyfunction!(tag_keys, m)?)?;
    m.add_function(wrap_pyfunction!(mix_stake, m)?)?;
    m.add_function(wrap_pyfunction!(mix_deck, m)?)?;
    m.add_function(wrap_pyfunction!(mix_goal, m)?)?;
    m.add_function(wrap_pyfunction!(start_kit_for_seed, m)?)?;
    m.add_function(wrap_pyfunction!(kit_items, m)?)?;
    m.add_function(wrap_pyfunction!(episode_kit, m)?)?;
    m.add_function(wrap_pyfunction!(episode_challenge, m)?)?;
    m.add_function(wrap_pyfunction!(env_spec, m)?)?;
    m.add_function(wrap_pyfunction!(subsets_table, m)?)?;
    descriptors::register(m)?;
    m.add_function(wrap_pyfunction!(expert_py::expert_param_specs, m)?)?;
    m.add_function(wrap_pyfunction!(expert_py::expert_rule_names, m)?)?;
    m.add("IllegalActionError", py.get_type::<IllegalActionError>())?;
    Ok(())
}
