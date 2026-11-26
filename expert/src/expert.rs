//! The expert: one object per game lane that answers "what do I do now?".

use crate::act::{kind, kind_of_state, ty, Act, Legal};
use crate::blind;
use crate::cons;
use crate::cx::{Cx, Memory, Out};
use crate::packs;
use crate::params::Params;
use crate::play::{ExpertHandPlayer, HandPlayer};
use crate::reason::{LossDigest, Rule};
use crate::shop;
use crate::view::PublicView;
use balatro_engine::game::{Game, State};

pub struct Expert {
    pub params: Params,
    hand: Box<dyn HandPlayer + Send>,
    mem: Memory,
}

impl Expert {
    pub fn new(params: Params) -> Expert {
        Expert { params, hand: Box::new(ExpertHandPlayer::new()), mem: Memory::default() }
    }

    /// Swap the in-round engine (tests, search rollouts).
    pub fn with_hand_player(mut self, hp: Box<dyn HandPlayer + Send>) -> Expert {
        self.hand = hp;
        self
    }

    /// Forget everything about the previous game.
    pub fn new_game(&mut self) {
        self.mem = Memory::default();
    }

    pub fn n_decisions(&self) -> u64 {
        self.mem.n_decisions
    }
    pub fn slotcap_fallbacks(&self) -> u64 {
        self.mem.n_fallback_slotcap
    }

    /// Digest of the situation before the last hand decision, with the last rules fired.
    pub fn digest(&self) -> Option<LossDigest> {
        let mut d = self.mem.snap.clone()?;
        d.last_rules = self.mem.ring.iter().cloned().collect();
        Some(d)
    }

    /// Decide for state `g`. `legal` is what the host's screen allows, `kinds`
    /// the decision kinds this expert answers (`None` = not answered: the host
    /// plays this decision itself).
    pub fn decide(&mut self, g: &Game, legal: &Legal, kinds: u32) -> Option<Out> {
        let k = kind_of_state(g.state);
        if k == 0 || kinds & k == 0 {
            return None;
        }
        let v = PublicView::new(g);
        let Expert { params, hand, mem } = self;
        let mut cx = Cx { v, legal, p: params, mem, kinds };
        let out = match g.state {
            State::BlindSelect => {
                if let Some(o) = shop::order_move(&mut cx) {
                    Some(o)
                } else {
                    Some(blind::decide(&mut cx))
                }
            }
            State::SelectingHand => {
                let mut o = None;
                if kinds & kind::CONSUMABLE != 0 && legal.allows(ty::USE_CONSUMABLE) {
                    if let Some((i, pl)) = cons::best_held_use(&mut cx, true) {
                        let key = cx.v.consumables()[i].key.clone();
                        o = Some(Out::with(Act::UseConsumable(i, pl.targets), Rule::UseConsumableRound, format!("{key} v={:.1}", pl.value)));
                    }
                }
                match o {
                    Some(o) => Some(o),
                    None => hand.choose(&mut cx),
                }
            }
            State::RoundEval => Some(Out::new(Act::CashOut, Rule::CashOut)),
            State::Shop => Some(shop::decide(&mut cx)),
            State::PackOpen => Some(packs::decide(&mut cx)),
            State::GameOver => None,
        };
        if let Some(o) = &out {
            cx.mem.n_decisions += 1;
            let ante = g.ante;
            let _ = ante;
            cx.mem.note(o.rule, o.note.clone());
        }
        out
    }
}
