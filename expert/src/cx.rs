//! Decision context shared by the decision modules, and the per-game memory.

use crate::act::{Act, Legal};
use crate::params::Params;
use crate::reason::Rule;
use crate::view::PublicView;
use std::collections::{HashMap, VecDeque};

/// What the expert remembers within one game. Everything in it is derived from
/// public information (counters of its own actions and numbers it computed from
/// the public view).
#[derive(Default)]
pub struct Memory {
    /// (ante, round) of the shop visit the counters below belong to.
    pub visit: (i32, i32, u32),
    pub shop_actions: u32,
    pub rerolls: u32,
    /// Joker (center key) the expert committed to buy after selling to make room.
    pub committed_buy: Option<String>,
    /// Board signature the caches below were computed for.
    pub sig: u64,
    pub base_value: Option<f64>,
    pub owned_values: Option<Vec<f64>>,
    pub cand_values: HashMap<String, f64>,
    pub planet_values: HashMap<usize, f64>,
    /// Last decisions (rule, note) of this game.
    pub ring: VecDeque<(Rule, String)>,
    /// Snapshot before the last hand decision (for the loss digest).
    pub snap: Option<crate::reason::LossDigest>,
    pub n_decisions: u64,
    pub n_fallback_slotcap: u64,
}

impl Memory {
    pub fn note(&mut self, rule: Rule, detail: String) {
        if self.ring.len() >= 12 {
            self.ring.pop_front();
        }
        self.ring.push_back((rule, detail));
    }
    pub fn invalidate(&mut self) {
        self.base_value = None;
        self.owned_values = None;
        self.cand_values.clear();
        self.planet_values.clear();
    }
}

/// The decision a module returns: the action and the rule behind it.
#[derive(Clone, Debug)]
pub struct Out {
    pub act: Act,
    pub rule: Rule,
    pub note: String,
}

impl Out {
    pub fn new(act: Act, rule: Rule) -> Out {
        Out { act, rule, note: String::new() }
    }
    pub fn with(act: Act, rule: Rule, note: impl Into<String>) -> Out {
        Out { act, rule, note: note.into() }
    }
}

pub struct Cx<'a, 'b> {
    pub v: PublicView<'a>,
    pub legal: &'b Legal,
    pub p: &'b Params,
    pub mem: &'b mut Memory,
    pub kinds: u32,
}
