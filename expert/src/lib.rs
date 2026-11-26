//! ESP: the expert strategy program.
//!
//! Written Balatro knowledge plus the engine used as a calculator, playing full
//! runs with ZERO training. See `expert/README.md` for the architecture, the
//! fairness contract and how to add a rule.
//!
//! Modules: [`view`] (the fair `PublicView`; the only code that touches the
//! `Game`), [`params`] (the tunable registry), [`reason`] (rule ids, loss
//! digests), [`act`] (actions, legality mask, decision kinds), then the decision
//! modules [`blind`], [`play`], [`shop`], [`packs`], [`cons`], backed by
//! [`jokerval`], [`economy`] and [`knowledge`], tied together by [`expert`].

pub mod act;
pub mod blind;
pub mod cons;
pub mod cx;
pub mod economy;
pub mod expert;
pub mod jokerval;
pub mod knowledge;
pub mod packs;
pub mod params;
pub mod play;
pub mod reason;
pub mod shop;
pub mod view;

pub use act::{kind, Act, Legal};
pub use cx::Out;
pub use expert::Expert;
pub use params::{Params, P};
pub use reason::{LossDigest, Rule};
pub use view::PublicView;

#[cfg(test)]
mod rule_tests;
