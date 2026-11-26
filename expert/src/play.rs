//! In-round play: which cards to play or discard.
//!
//! The decision sits behind the [`HandPlayer`] trait so the shop, the tests and
//! later search can swap the in-round engine. The shipped implementation,
//! [`ExpertHandPlayer`], is this chain (the first rule that fires decides):
//!
//! 1. `BossLeafSell`   The Verdant Leaf debuffs every card until a joker is sold
//!    and the board cannot clear: sell the weakest joker (exact what-if).
//! 2. `PlaySureClear`  If some play clears the blind with certainty (exact
//!    preview, no luck, no face-down card, no Hook), play it. Among certain
//!    clears nothing else matters for the blind, so prefer the one that keeps
//!    scaling jokers growing: avoid face cards while Ride the Bus is owned and
//!    avoid the most-played hand type while Obelisk is owned; then the play that
//!    pays most dollars (Gold seals, Lucky), then the fewest cards.
//! 3. the engine tactician (`tactics.rs`, a fair solver over canonical
//!    determinized worlds: `Lookahead1` = expected best-play improvement from
//!    redraws sampled out of the PUBLIC deck composition; `Rollout` = play the
//!    round out) decides between the best play and a discard. This is where
//!    boss-specific play comes from, by simulation rather than by case: The
//!    Needle (one hand: only the play that clears matters), The Water / The
//!    Needle restore, The Hook (random discards: the sim draws them), The Arm
//!    (levels the played hand down: the sim shows the loss), The Psychic /
//!    The Mouth / The Eye (the preview marks rejected and unselectable plays),
//!    The Tooth (dollars per card), The Pillar, debuffed suits and face-down
//!    cards (the sim draws the hidden cards from the public pool), The Wall /
//!    Violet Vessel (pace: the clear probability reflects it).
//! 4. `PlayBestPreview` when the tactician abstains, or proposes something the
//!    env cannot name (a slot >= 8): the highest exact preview.
//!
//! With `PlayKind = 0` step 3 is replaced by "play the best preview, never
//! discard": this project measured that costing 31 points of win rate against the
//! net, which is why the default is the lookahead.

use crate::act::{ty, Act};
use crate::cx::{Cx, Out};
use crate::economy;
use crate::jokerval;
use crate::params::P;
use crate::reason::{LossDigest, Rule};
use crate::view::calc::{self, PlayTable, TacticianKind, ENV_SLOTS};
use balatro_engine::game::BlindKind;
use balatro_engine::tactics::{Choice, Scope, Tactician};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandChoice {
    Play(Vec<usize>),
    Discard(Vec<usize>),
}

/// The in-round decision engine. Implementations may keep scratch state but
/// must read the game only through the context's `PublicView`.
pub trait HandPlayer {
    /// Decide for a `SelectingHand` state. `None` = no opinion.
    fn choose(&mut self, cx: &mut Cx) -> Option<Out>;
    fn name(&self) -> &'static str;
}

pub struct ExpertHandPlayer {
    tact: Tactician,
    /// Same solver with more worlds, used on the last hand of a round.
    tact_last: Tactician,
    kind_code: u8,
    k_worlds: usize,
    k_last: usize,
}

impl ExpertHandPlayer {
    pub fn new() -> ExpertHandPlayer {
        ExpertHandPlayer {
            tact: calc::new_tactician(TacticianKind::Rollout, 8),
            tact_last: calc::new_tactician(TacticianKind::Rollout, 24),
            kind_code: 2,
            k_worlds: 8,
            k_last: 24,
        }
    }

    fn sync(&mut self, cx: &Cx) {
        let code = cx.p.f(P::PlayKind).round() as u8;
        let k = cx.p.f(P::KWorlds).round() as usize;
        let kl = cx.p.f(P::KWorldsLast).round() as usize;
        if (code != self.kind_code || k != self.k_worlds || kl != self.k_last) && code > 0 {
            let kind = if code >= 2 { TacticianKind::Rollout } else { TacticianKind::Lookahead1 };
            self.tact = calc::new_tactician(kind, k);
            self.tact_last = calc::new_tactician(kind, if kl == 0 { k } else { kl });
        }
        self.kind_code = code;
        self.k_worlds = k;
        self.k_last = kl;
    }
}

impl Default for ExpertHandPlayer {
    fn default() -> Self {
        Self::new()
    }
}

/// Is `pos` an acceptable selection for a play (`is_play`) / discard under the
/// host's mask?
pub fn legal_selection(cx: &Cx, pos: &[usize], is_play: bool) -> bool {
    let b = cx.legal.select_bounds[if is_play { 0 } else { 1 }];
    let t = if is_play { ty::PLAY } else { ty::DISCARD };
    if !cx.legal.allows(t) || pos.is_empty() || (pos.len() as i32) < b[0] || (pos.len() as i32) > b[1] {
        return false;
    }
    if pos.iter().any(|&p| p >= ENV_SLOTS || !cx.legal.card[p]) {
        return false;
    }
    // Every forced card (Cerulean Bell), also one sitting beyond the slots the env
    // can name: then no nameable selection is legal and the expert abstains.
    (0..cx.legal.card_forced.len()).all(|i| !cx.legal.card_forced[i] || pos.contains(&i))
}

fn best_legal_index(cx: &Cx, t: &PlayTable, pred: impl Fn(usize) -> bool) -> Option<usize> {
    let mut best: Option<usize> = None;
    for i in 0..t.subs.len() {
        if !t.pv[i].valid || !pred(i) || !legal_selection(cx, &t.subs[i].to_vec(), true) {
            continue;
        }
        if best.map(|b| t.score_avg[i] > t.score_avg[b]).unwrap_or(true) {
            best = Some(i);
        }
    }
    best
}

fn blind_key(cx: &Cx) -> String {
    match cx.v.boss_state() {
        Some(b) => b.key.clone(),
        None => match cx.v.blind_kind() {
            Some(BlindKind::Small) => "bl_small".into(),
            Some(BlindKind::Big) => "bl_big".into(),
            _ => "bl_boss".into(),
        },
    }
}

/// Snapshot for the loss digest, taken at every hand decision.
fn snapshot(cx: &mut Cx, best: f64) {
    let v = cx.v;
    let req = v.blind_chips();
    let first = v.hands_played_this_round() == 0 && v.discards_per_round() == v.discards_left();
    let adeq = if first || cx.mem.snap.as_ref().map(|s| s.round != v.round()).unwrap_or(true) {
        economy::board_adequacy_in_play(cx)
    } else {
        cx.mem.snap.as_ref().map(|s| s.adequacy).unwrap_or(0.0)
    };
    let d = LossDigest {
        ante: v.ante(),
        round: v.round(),
        blind: blind_key(cx),
        req,
        round_chips: v.round_chips(),
        best_preview: best,
        shortfall: if req > 0.0 { (req - v.round_chips() - best) / req } else { 0.0 },
        hands_left: v.hands_left(),
        discards_left: v.discards_left(),
        dollars: v.dollars(),
        jokers: v.joker_keys().iter().map(|k| k.trim_start_matches("j_").to_string()).collect(),
        n_consumables: v.consumables().len(),
        adequacy: adeq,
        last_rules: vec![],
    };
    cx.mem.snap = Some(d);
}

impl HandPlayer for ExpertHandPlayer {
    fn name(&self) -> &'static str {
        "expert-hand"
    }

    fn choose(&mut self, cx: &mut Cx) -> Option<Out> {
        self.sync(cx);
        let v = cx.v;
        let seed = calc::public_seed(&v, 1);
        let table = calc::play_table(&v, seed);
        let best_any = best_legal_index(cx, &table, |_| true);
        let best_score = best_any.map(|i| table.score_avg[i]).unwrap_or(0.0);
        snapshot(cx, best_score);

        // 1. The Verdant Leaf.
        if let Some(o) = leaf_rule(cx, &table, best_score, seed) {
            return Some(o);
        }

        // 2. A certain clear.
        let hand = v.hand();
        let bus = v.has_joker("j_ride_the_bus");
        let obelisk = v.has_joker("j_obelisk");
        let pareidolia = v.has_joker("j_pareidolia");
        let most = v.most_played();
        let mut best_clear: Option<(usize, (i32, i64, usize, i64))> = None;
        for i in 0..table.subs.len() {
            if !table.sure_clear[i] || !legal_selection(cx, &table.subs[i].to_vec(), true) {
                continue;
            }
            let pos = table.subs[i].to_vec();
            let mut pen = 0;
            if bus && pos.iter().any(|&p| hand[p].is_face(pareidolia)) {
                pen += 1;
            }
            if obelisk && table.pv[i].hand == most {
                pen += 1;
            }
            let key = (pen, -(table.pv[i].dollars as i64), pos.len(), -(table.score_avg[i] as i64));
            if best_clear.map(|b| key < b.1).unwrap_or(true) {
                best_clear = Some((i, key));
            }
        }
        if let Some((i, _)) = best_clear {
            return Some(Out::with(Act::Play(table.subs[i].to_vec()), Rule::PlaySureClear, format!("{:.0}", table.score_avg[i])));
        }

        // 3. Tactician (or the no-discard preview player).
        if self.kind_code > 0 {
            // The last hand of a round with discards left: the discard-or-play call
            // decides the blind, so it gets the larger sample (a play that cannot clear
            // is only right if no discard line has a real chance).
            let last_hand = v.hands_left() <= 1 && v.discards_left() > 0;
            let t = if last_hand { &mut self.tact_last } else { &mut self.tact };
            if let Some(pick) = calc::tactics_decide(t, &v, seed, Scope::Hand) {
                let (pos, is_play) = match &pick.choice {
                    Choice::Play(p) => (p.clone(), true),
                    Choice::Discard(p) => (p.clone(), false),
                };
                if legal_selection(cx, &pos, is_play) {
                    let note = format!("c{} s{}", pick.n_candidates, pick.n_sims);
                    return Some(if is_play {
                        Out::with(Act::Play(pos), Rule::PlayTactician, note)
                    } else {
                        Out::with(Act::Discard(pos), Rule::DiscardTactician, note)
                    });
                }
                // A discard that also names slots the env cannot encode: drop those.
                if !is_play {
                    let trimmed: Vec<usize> = pos.iter().copied().filter(|&p| p < ENV_SLOTS).collect();
                    if !trimmed.is_empty() && legal_selection(cx, &trimmed, false) {
                        return Some(Out::with(Act::Discard(trimmed), Rule::DiscardTactician, "trim"));
                    }
                }
                cx.mem.n_fallback_slotcap += 1;
                if std::env::var("ESP_DEBUG").is_ok() {
                    eprintln!("slotcap fallback: {:?} play={} bounds={:?} forced={:?} hand_len={} state_hands={} disc={}",
                        pos, is_play, cx.legal.select_bounds, cx.legal.card_forced, v.hand_len(), v.hands_left(), v.discards_left());
                }
                if let Some(i) = best_any {
                    return Some(Out::with(Act::Play(table.subs[i].to_vec()), Rule::PlaySlotCapFallback, ""));
                }
            }
        }
        // 4. Best preview.
        best_any.map(|i| {
            let r = if v.hands_left() <= 1 { Rule::PlayLastHandBest } else { Rule::PlayBestPreview };
            Out::with(Act::Play(table.subs[i].to_vec()), r, format!("{:.0}", table.score_avg[i]))
        })
    }
}

/// The Verdant Leaf: every card is debuffed until a joker is sold. If nothing
/// clears and selling the weakest joker raises the best play enough, sell it.
fn leaf_rule(cx: &mut Cx, table: &PlayTable, best_score: f64, seed: u64) -> Option<Out> {
    let v = cx.v;
    let b = v.boss_state()?;
    if b.key != "bl_final_leaf" || b.disabled || v.jokers().is_empty() {
        return None;
    }
    let need = v.blind_chips() - v.round_chips();
    if best_score >= need || table.sure_clear.iter().any(|&c| c) {
        return None;
    }
    let (slot, _) = jokerval::weakest_sellable(cx)?;
    let after = calc::best_score_after(&v, seed, &[calc::Edit::SellJoker(slot)]);
    if after >= best_score.max(1.0) * cx.p.f(P::LeafSellGain) && after > best_score {
        return Some(Out::with(Act::SellJoker(slot), Rule::BossLeafSell, format!("{best_score:.0}->{after:.0}")));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::act::Legal;
    use crate::cx::Memory;
    use crate::params::Params;
    use crate::view::PublicView;
    use balatro_engine::game::Game;

    pub fn permissive(g: &Game) -> Legal {
        let mut l = Legal::default();
        for i in 0..g.hand.len().min(8) {
            l.card[i] = true;
        }
        l.action_type[ty::PLAY] = true;
        l.action_type[ty::DISCARD] = g.discards_left > 0;
        l.select_bounds = [[1, 5], [1, 5]];
        l
    }

    fn play_state(seed: &str) -> Game {
        let mut g = Game::new_run(seed);
        g.select_blind();
        g
    }

    #[test]
    fn plays_something_legal_in_a_fresh_round() {
        let g = play_state("ESPTEST1");
        let legal = permissive(&g);
        let p = Params::default();
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: crate::act::kind::ALL };
        let mut hp = ExpertHandPlayer::new();
        let o = hp.choose(&mut cx).expect("a decision");
        match o.act {
            Act::Play(pos) | Act::Discard(pos) => {
                assert!(!pos.is_empty() && pos.len() <= 5 && pos.iter().all(|&i| i < 8));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn a_sure_clear_is_played_and_never_a_discard() {
        // Give the player a board that trivially clears ante-1 small blind in one hand.
        let mut g = play_state("ESPTEST2");
        for _ in 0..6 {
            g.debug_add_joker("j_joker", None);
            if g.jokers.len() >= 5 {
                break;
            }
        }
        g.chips = g.blind.as_ref().unwrap().chips - 1.0; // one chip short: any play clears
        let legal = permissive(&g);
        let p = Params::default();
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: crate::act::kind::ALL };
        let o = ExpertHandPlayer::new().choose(&mut cx).unwrap();
        assert_eq!(o.rule, Rule::PlaySureClear);
        assert!(matches!(o.act, Act::Play(_)));
    }

    #[test]
    fn needle_style_single_hand_prefers_a_play_over_a_discard_when_it_clears() {
        let mut g = play_state("ESPTEST3");
        g.hands_left = 1;
        g.chips = g.blind.as_ref().unwrap().chips - 1.0;
        let legal = permissive(&g);
        let p = Params::default();
        let mut mem = Memory::default();
        let mut cx = Cx { v: PublicView::new(&g), legal: &legal, p: &p, mem: &mut mem, kinds: crate::act::kind::ALL };
        let o = ExpertHandPlayer::new().choose(&mut cx).unwrap();
        assert!(matches!(o.act, Act::Play(_)), "{o:?}");
    }
}
