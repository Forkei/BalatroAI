//! The expert strategy program (`balatro-expert`, the `expert/` crate) inside the
//! vectorised env: `BalatroVecEnv.expert_actions(params=None, kinds=None)`
//! returns the five action arrays `step_arrays` takes, computed in parallel, plus
//! which lanes the expert answered.
//!
//! Layers:
//! * [`lane_decide`] (pure Rust, no Python): one lane's decision, converted to an
//!   env [`Action`] and VALIDATED against the lane's masks. An expert action that
//!   the masks reject is replaced by "first legal action" (`a_type = -1`) and
//!   counted, so a rule bug can cost a game but never crash a run.
//! * [`ExpertBank`]: one `Expert` per lane (per-game memory), a parameter vector,
//!   and the records of finished games (loss digests, rule histograms).
//! * the pyo3 glue, a few lines of which are hooked into `lib.rs`.
//!
//! Fairness: the expert reads the game only through `PublicView`
//! (`expert/src/view`); this file only feeds it the `Game` and the masks.

use crate::core::{Action, EnvCore, Masks};
use crate::packed::MAX_TGT;
use crate::spec::{MAX_CONS, MAX_HAND, MAX_JOKERS, MAX_PACK, N_ACTION_TYPES, N_PACKS, N_SHOP};
use crate::subsets;
use crate::vecenv::VecCore;
use balatro_expert::act::Act;
use balatro_expert::{kind, Expert, Legal, Params, Rule};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Mutex;

/// Field-for-field copy of the env masks into the expert's `Legal`.
pub fn legal_from_masks(m: &Masks) -> Legal {
    // The expert knows the 17 original action types; the types the env added
    // since (reroll_boss, revision 5) are never part of its choices.
    debug_assert!(N_ACTION_TYPES >= balatro_expert::act::ty::N);
    let _ = (MAX_CONS, MAX_HAND, MAX_JOKERS, MAX_PACK, N_PACKS, N_SHOP);
    let mut action_type = [false; balatro_expert::act::ty::N];
    action_type.copy_from_slice(&m.action_type[..balatro_expert::act::ty::N]);
    Legal {
        action_type,
        card: m.card,
        card_forced: m.card_forced,
        joker_sell: m.joker_sell,
        joker_move: m.joker_move,
        consumable_sell: m.consumable_sell,
        consumable_use: m.consumable_use,
        shop_buy: m.shop_buy,
        shop_buy_and_use: m.shop_buy_and_use,
        pack_open: m.pack_open,
        pack_pick: m.pack_pick,
        select_bounds: m.select_bounds,
        use_target_bounds: m.use_target_bounds,
    }
}

/// Expert action -> env action (1:1).
pub fn to_env_action(a: &Act) -> Action {
    match a {
        Act::SelectBlind => Action::SelectBlind,
        Act::SkipBlind => Action::SkipBlind,
        Act::Play(p) => Action::Play(p.clone()),
        Act::Discard(p) => Action::Discard(p.clone()),
        Act::SellJoker(i) => Action::SellJoker(*i),
        Act::SellConsumable(i) => Action::SellConsumable(*i),
        Act::UseConsumable(i, t) => Action::UseConsumable(*i, t.clone()),
        Act::MoveJoker(a, b) => Action::MoveJoker(*a, *b),
        Act::Buy(i) => Action::Buy(*i),
        Act::BuyAndUse(i) => Action::BuyAndUse(*i),
        Act::Reroll => Action::Reroll,
        Act::OpenPack(i) => Action::OpenPack(*i),
        Act::PickPack(i, t) => Action::PickPackCard(*i, t.clone()),
        Act::SkipPack => Action::SkipPack,
        Act::CashOut => Action::CashOut,
        Act::EndShop => Action::EndShop,
    }
}

/// What a lane's expert produced for one step.
#[derive(Clone, Debug)]
pub struct LaneOut {
    /// `None`: not answered (decision kind not selected, or no legal action).
    pub action: Option<Action>,
    pub rule: Rule,
    /// The expert proposed something the masks reject: the host falls back.
    pub illegal: bool,
    pub note: String,
}

/// One lane's decision, validated against the lane's masks.
pub fn lane_decide(expert: &mut Expert, core: &EnvCore, masks: &Masks, kinds: u32) -> LaneOut {
    let legal = legal_from_masks(masks);
    match expert.decide(&core.game, &legal, kinds) {
        None => LaneOut { action: None, rule: Rule::NotAnswered, illegal: false, note: String::new() },
        Some(o) => {
            let a = to_env_action(&o.act);
            // Plays / discards must be nameable by the 218 static subsets.
            let nameable = match &a {
                Action::Play(p) | Action::Discard(p) => subset_index(p).is_some(),
                _ => true,
            };
            let checked = if nameable { core.validate_with(&a, masks).map_err(|e| e.to_string()) } else { Err("not nameable".into()) };
            match checked {
                Ok(_) => LaneOut { action: Some(a), rule: o.rule, illegal: false, note: o.note },
                Err(e) => LaneOut { action: None, rule: Rule::FallbackLegal, illegal: true, note: format!("{:?}: {} [{e}]", o.act, o.note) },
            }
        }
    }
}

/// Index of a hand-position set in the 218 static subsets.
pub fn subset_index(pos: &[usize]) -> Option<usize> {
    let mut p = pos.to_vec();
    p.sort_unstable();
    subsets::table().iter().position(|s| s.to_vec() == p)
}

/// Record of one finished game.
#[derive(Clone, Debug, Default)]
pub struct GameRecord {
    pub seed: String,
    pub decisions: u64,
    pub digest: String,
    pub rules: Vec<u32>,
    pub illegal: u32,
    pub slotcap: u64,
}

struct Lane {
    expert: Expert,
    episode: u64,
    seed: String,
    rules: Vec<u32>,
    illegal: u32,
    out: Option<LaneOut>,
    finished: Vec<GameRecord>,
}

pub struct ExpertBank {
    lanes: Vec<Mutex<Lane>>,
    pub params: Params,
    pub total_illegal: u64,
}

impl ExpertBank {
    pub fn new(n: usize, params: Params) -> ExpertBank {
        let lanes = (0..n)
            .map(|_| {
                Mutex::new(Lane {
                    expert: Expert::new(params.clone()),
                    episode: u64::MAX,
                    seed: String::new(),
                    rules: vec![0; Rule::ALL.len()],
                    illegal: 0,
                    out: None,
                    finished: Vec::new(),
                })
            })
            .collect();
        ExpertBank { lanes, params, total_illegal: 0 }
    }

    pub fn set_params(&mut self, p: Params) {
        for l in &self.lanes {
            l.lock().unwrap().expert.params = p.clone();
        }
        self.params = p;
    }

    /// Run every lane's expert on the vec env's current state, in parallel.
    pub fn run(&mut self, vc: &mut VecCore, kinds: u32, active: Option<&[u8]>) {
        let lanes = &self.lanes;
        vc.par_slots(|i, slot, _p, _r, _c| {
            let mut lane = lanes[i].lock().unwrap();
            let core = &slot.core;
            if lane.episode != core.episode {
                // a new game started on this lane: archive the previous one
                if lane.episode != u64::MAX {
                    let rec = GameRecord {
                        seed: std::mem::take(&mut lane.seed),
                        decisions: lane.expert.n_decisions(),
                        digest: lane.expert.digest().map(|d| d.to_line()).unwrap_or_default(),
                        rules: std::mem::replace(&mut lane.rules, vec![0; Rule::ALL.len()]),
                        illegal: lane.illegal,
                        slotcap: lane.expert.slotcap_fallbacks(),
                    };
                    lane.finished.push(rec);
                }
                lane.expert.new_game();
                lane.illegal = 0;
                lane.episode = core.episode;
                lane.seed = core.seed.clone();
            }
            if core.done || active.map(|a| a[i] == 0).unwrap_or(false) {
                lane.out = None;
                return;
            }
            let o = lane_decide(&mut lane.expert, core, &slot.masks, kinds);
            if o.action.is_some() || o.illegal {
                lane.rules[o.rule as usize] += 1;
            }
            if o.illegal {
                lane.illegal += 1;
            }
            lane.out = Some(o);
        });
    }
}

/// Parse `params`: None, a list of floats, a dict name -> value, or a string
/// (`Name = value` lines, or a path to a file with them).
fn parse_params(obj: Option<&Bound<'_, PyAny>>, base: &Params) -> PyResult<Option<Params>> {
    let Some(o) = obj else { return Ok(None) };
    if o.is_none() {
        return Ok(None);
    }
    if let Ok(v) = o.extract::<Vec<f32>>() {
        return Params::from_slice(&v).map(Some).map_err(PyValueError::new_err);
    }
    if let Ok(d) = o.downcast::<PyDict>() {
        let mut txt = String::new();
        for (k, v) in d.iter() {
            let k: String = k.extract()?;
            let v: f32 = v.extract()?;
            txt.push_str(&format!("{k} = {v}\n"));
        }
        let mut p = base.to_text();
        p.push_str(&txt);
        return Params::from_text(&p).map(Some).map_err(PyValueError::new_err);
    }
    if let Ok(s) = o.extract::<String>() {
        let text = if std::path::Path::new(&s).is_file() {
            std::fs::read_to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?
        } else {
            s
        };
        return Params::from_text(&text).map(Some).map_err(PyValueError::new_err);
    }
    Err(PyValueError::new_err("params must be None, a list of floats, a dict or a string"))
}

fn parse_kinds(obj: Option<&Bound<'_, PyAny>>) -> PyResult<u32> {
    let Some(o) = obj else { return Ok(kind::ALL) };
    if o.is_none() {
        return Ok(kind::ALL);
    }
    if let Ok(m) = o.extract::<u32>() {
        return Ok(m);
    }
    if let Ok(names) = o.extract::<Vec<String>>() {
        let mut m = 0;
        for n in names {
            m |= kind::parse(&n).ok_or_else(|| PyValueError::new_err(format!("unknown kind {n}")))?;
        }
        return Ok(m);
    }
    Err(PyValueError::new_err("kinds must be None, an int mask or a list of names"))
}

/// Body of `BalatroVecEnv.expert_actions`.
pub fn py_expert_actions<'py>(
    py: Python<'py>,
    vc: &mut VecCore,
    bank: &mut Option<ExpertBank>,
    params: Option<&Bound<'py, PyAny>>,
    kinds: Option<&Bound<'py, PyAny>>,
    active: Option<PyReadonlyArray1<'py, u8>>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = vc.n();
    let act_vec: Option<Vec<u8>> = match &active {
        Some(a) => {
            let s = a.as_slice().map_err(|_| PyValueError::new_err("active must be C-contiguous"))?;
            if s.len() != n {
                return Err(PyValueError::new_err("active must have one entry per lane"));
            }
            Some(s.to_vec())
        }
        None => None,
    };
    let kinds = parse_kinds(kinds)?;
    let b = bank.get_or_insert_with(|| ExpertBank::new(n, Params::default()));
    if let Some(p) = parse_params(params, &b.params)? {
        b.set_params(p);
    }
    py.allow_threads(|| b.run(vc, kinds, act_vec.as_deref()));

    let mut a_type = vec![-1i64; n];
    let mut a_sub = vec![0i64; n];
    let mut a_ptr = vec![0i64; n];
    let mut a_tgt = vec![0i64; n * MAX_TGT];
    let mut a_ntgt = vec![0i64; n];
    let mut answered = vec![0u8; n];
    let mut rule = vec![Rule::NotAnswered as u8; n];
    let mut illegal = vec![0u8; n];
    for i in 0..n {
        let lane = b.lanes[i].lock().unwrap();
        let Some(o) = &lane.out else { continue };
        rule[i] = o.rule as u8;
        if o.illegal {
            illegal[i] = 1;
            b.total_illegal += 1;
        }
        let Some(a) = &o.action else { continue };
        answered[i] = 1;
        a_type[i] = a.type_index() as i64;
        match a {
            Action::Play(p) | Action::Discard(p) => a_sub[i] = subset_index(p).unwrap_or(0) as i64,
            Action::SellJoker(x) | Action::SellConsumable(x) | Action::Buy(x) | Action::BuyAndUse(x)
            | Action::OpenPack(x) => a_ptr[i] = *x as i64,
            Action::MoveJoker(f, t) => {
                a_ptr[i] = *f as i64;
                a_tgt[i * MAX_TGT] = *t as i64;
            }
            Action::UseConsumable(x, t) | Action::PickPackCard(x, t) => {
                a_ptr[i] = *x as i64;
                a_ntgt[i] = t.len().min(MAX_TGT) as i64;
                for (k, &c) in t.iter().take(MAX_TGT).enumerate() {
                    a_tgt[i * MAX_TGT + k] = c as i64;
                }
            }
            _ => {}
        }
    }
    let d = PyDict::new(py);
    d.set_item("a_type", a_type.into_pyarray(py))?;
    d.set_item("a_sub", a_sub.into_pyarray(py))?;
    d.set_item("a_ptr", a_ptr.into_pyarray(py))?;
    let tg = PyArray1::from_vec(py, a_tgt).reshape([n, MAX_TGT])?;
    d.set_item("a_tgt", tg)?;
    d.set_item("a_ntgt", a_ntgt.into_pyarray(py))?;
    d.set_item("answered", answered.into_pyarray(py))?;
    d.set_item("rule", rule.into_pyarray(py))?;
    d.set_item("illegal", illegal.into_pyarray(py))?;
    let _: Option<&Bound<'_, PyArray2<i64>>> = None;
    Ok(d)
}

/// Records of games finished since the last call: list of dicts
/// `{seed, decisions, digest, rules: {name: count}, illegal, slotcap}`. The
/// game in progress on a lane is archived when the lane starts its next game,
/// i.e. at the next `expert_actions` call after the step that ended it.
pub fn py_take_records<'py>(py: Python<'py>, bank: &mut Option<ExpertBank>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    let Some(b) = bank else { return Ok(out) };
    for l in &b.lanes {
        let mut lane = l.lock().unwrap();
        for r in lane.finished.drain(..) {
            let d = PyDict::new(py);
            d.set_item("seed", r.seed)?;
            d.set_item("decisions", r.decisions)?;
            d.set_item("digest", r.digest)?;
            d.set_item("illegal", r.illegal)?;
            d.set_item("slotcap", r.slotcap)?;
            let rd = PyDict::new(py);
            for (k, c) in Rule::ALL.iter().zip(&r.rules) {
                if *c > 0 {
                    rd.set_item(k.name(), *c)?;
                }
            }
            d.set_item("rules", rd)?;
            out.append(d)?;
        }
    }
    Ok(out)
}

/// `balatro_env.expert_param_specs()` -> list of (name, default, lo, hi, doc).
#[pyfunction]
pub fn expert_param_specs() -> Vec<(String, f32, f32, f32, String)> {
    balatro_expert::params::SPECS
        .iter()
        .map(|s| (s.name.to_string(), s.default, s.lo, s.hi, s.doc.to_string()))
        .collect()
}

/// `balatro_env.expert_rule_names()` -> rule names indexed by the `rule` array.
#[pyfunction]
pub fn expert_rule_names() -> Vec<String> {
    Rule::ALL.iter().map(|r| r.name().to_string()).collect()
}
