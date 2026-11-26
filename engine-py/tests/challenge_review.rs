//! Adversarial review of the challenge hook (the development log 29.26, "Review").
//!
//! * A face-down hand card (X-ray Vision's own roll, The Wheel / House / Mark / Fish) shows the net nothing of its
//!   identity: over random walks of every challenge, the observation row is bit-identical when the rank, suit,
//!   enhancement, edition, seal and permanent bonus of every face-down hand card are swapped for others.
//! * The observation a non-challenge episode produces cannot read a challenge: the hash of a plain episode's
//!   observations is the same whether the config carries the challenge keys (unset) or not, and the challenge-only
//!   columns of a plain episode stay at the values they have without the keys.
//! * Money the observation promises is money the engine moves: the shown sell value of a joker / consumable, the
//!   shown cost of a shop card / voucher / pack and the shown reroll cost are what the action costs, over the walks
//!   of all 20 challenges (Inflation, coupons, rentals, Astronomer: every price rule of the challenges).

use balatro_engine::card::{Edition, Enhancement, Seal, Suit};
use balatro_engine::challenge::CHALLENGES;
use balatro_engine::game::State;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, N_CHALLENGES};
use balatro_env::packed::*;
use balatro_env::spec::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn cfg(challenge: Option<usize>, version: u8, solver: bool) -> EnvConfig {
    let mut c = EnvConfig::default().with_obs_version(version);
    c.challenge = challenge.map(|i| i as u8);
    c.auto_order = true;
    c.max_steps = 1_000_000;
    if solver {
        c.tactician = Some(balatro_engine::tactics::TacticianKind::MaxPlay);
        c.tactician_scope = balatro_engine::tactics::Scope::Hand;
    }
    c
}

fn fnv(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
}

fn obs_hash(e: &EnvCore) -> u64 {
    let mut f = vec![0f32; OBS_F];
    let mut i = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut i);
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    f.iter().for_each(|x| fnv(&mut h, x.to_bits() as u64));
    i.iter().for_each(|x| fnv(&mut h, *x as u64));
    h
}

fn obs_vec(e: &EnvCore) -> (Vec<f32>, Vec<i64>) {
    let mut f = vec![0f32; OBS_F];
    let mut i = vec![0i64; OBS_I];
    e.obs_into(&mut f, &mut i);
    (f, i)
}

/// The names of the observation arrays (and the first index in each) that differ between two rows.
fn diff_fields(a: &(Vec<f32>, Vec<i64>), b: &(Vec<f32>, Vec<i64>)) -> String {
    let mut out = String::new();
    for fs in OBS_F_FIELDS.iter() {
        let r = fs.offset..fs.offset + fs.len;
        if let Some(k) = r.clone().find(|&k| a.0[k].to_bits() != b.0[k].to_bits()) {
            out += &format!(" {}[{}]: {} vs {};", fs.name, k - fs.offset, a.0[k], b.0[k]);
        }
    }
    for fs in OBS_I_FIELDS.iter() {
        let r = fs.offset..fs.offset + fs.len;
        if let Some(k) = r.clone().find(|&k| a.1[k] != b.1[k]) {
            out += &format!(" {}[{}]: {} vs {};", fs.name, k - fs.offset, a.1[k], b.1[k]);
        }
    }
    out
}

fn random_action(e: &EnvCore, rng: &mut Rng) -> Action {
    let legal = e.legal_actions();
    assert!(!legal.is_empty());
    if e.config.tactician.is_some() && e.game.state == State::SelectingHand && rng.below(100) < 90 {
        if let Some(a) = legal.iter().find(|a| matches!(a, Action::Play(_))) {
            return a.clone();
        }
    }
    if rng.below(100) < 55 {
        let prog: Vec<&Action> = legal
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    Action::SelectBlind
                        | Action::CashOut
                        | Action::EndShop
                        | Action::SkipPack
                        | Action::Buy(_)
                        | Action::BuyAndUse(_)
                        | Action::OpenPack(_)
                        | Action::PickPackCard(..)
                        | Action::UseConsumable(..)
                        | Action::Reroll
                        | Action::SellJoker(_)
                        | Action::SellConsumable(_)
                )
            })
            .collect();
        if !prog.is_empty() {
            return prog[rng.below(prog.len())].clone();
        }
    }
    legal[rng.below(legal.len())].clone()
}

/// A walk of one challenge: calls `visit` before every action.
fn walk(ci: usize, k: u64, version: u8, steps: usize, mut visit: impl FnMut(&mut EnvCore, &Action, &str)) {
    let solver = k > 0;
    let mut e = EnvCore::new(cfg(Some(ci), version, solver));
    e.reset(&seed_from_int(77_000 + 100 * ci as u64 + k));
    let mut rng = Rng(0xFEED ^ (ci as u64) << 8 ^ k);
    for step in 0..steps {
        if e.done {
            break;
        }
        let a = random_action(&e, &mut rng);
        let what = format!("{} walk {k} step {step} ({:?}) {a:?}", CHALLENGES[ci].id, e.game.state);
        visit(&mut e, &a, &what);
        if k > 0 && matches!(a, Action::Play(_)) && rng.below(100) < 93 {
            if let Some(b) = e.game.blind.as_ref() {
                e.game.chips = b.chips;
            }
        }
        e.step(&a).unwrap_or_else(|err| panic!("{what}: legal action rejected: {err}"));
    }
}

#[test]
fn a_face_down_card_shows_the_net_nothing_of_itself() {
    // The identity of a face-down hand card is swapped with that of a card of the draw pile (an unseen card too): every
    // public fact stays as it was (the multiset of the full deck, of the draw pile plus the face-down cards that the deck
    // view counts as remaining, the money, the jokers) and the observation row must not move by one bit.
    let mut checked = 0usize;
    let mut states_with_hidden = 0usize;
    let mut xray_states = 0usize;
    for ci in 0..N_CHALLENGES {
        // (X-ray Vision, index 4, is where the face-down cards are: more walks there)
        for k in 0..(if ci == 4 { 30u64 } else { 4 }) {
            for version in [4u8, 5] {
                walk(ci, k, version, 1500, |e, _a, what| {
                    let hidden: Vec<usize> =
                        e.game.hand.iter().enumerate().filter(|(_, c)| c.face_down).map(|(i, _)| i).collect();
                    if hidden.is_empty() || e.game.state != State::SelectingHand || e.game.deck.cards.is_empty() {
                        return;
                    }
                    states_with_hidden += 1;
                    if ci == 4 {
                        xray_states += 1;
                    }
                    let before = obs_vec(e);
                    let saved_hand: Vec<_> = hidden.iter().map(|&i| e.game.hand[i].clone()).collect();
                    let saved_deck = e.game.deck.cards.clone();
                    for (n, &i) in hidden.iter().enumerate() {
                        let j = (e.game.deck.cards.len() * (n + 1) / (hidden.len() + 1)).min(e.game.deck.cards.len() - 1);
                        // the whole card moves (debuff, marks and bonuses are properties of the physical card); only the
                        // place-bound flags stay where they were
                        let (a, b) = (&mut e.game.hand[i], &mut e.game.deck.cards[j]);
                        let (fa, fb) = ((a.face_down, a.forced_selection), (b.face_down, b.forced_selection));
                        std::mem::swap(a, b);
                        (a.face_down, a.forced_selection) = fa;
                        (b.face_down, b.forced_selection) = fb;
                    }
                    let after = obs_vec(e);
                    for (&i, c) in hidden.iter().zip(saved_hand) {
                        e.game.hand[i] = c;
                    }
                    e.game.deck.cards = saved_deck;
                    assert!(
                        before == after,
                        "{what}: the observation reads the identity of a face-down hand card:{}",
                        diff_fields(&before, &after)
                    );
                    checked += 1;
                });
            }
        }
    }
    assert!(states_with_hidden > 1000 && xray_states > 500, "only {states_with_hidden} / {xray_states} states with a face-down card");
    eprintln!("face-down leak check: {checked} states ({xray_states} in X-ray Vision)");
}

/// The shown prices are the prices paid.
#[test]
fn shown_prices_are_paid_prices_in_every_challenge() {
    let mut buys = 0usize;
    let mut sells = 0usize;
    let mut rerolls = 0usize;
    let mut packs = 0usize;
    for ci in 0..N_CHALLENGES {
        for k in 0..3u64 {
            let version = if k == 0 { 4u8 } else { 5 };
            // the same walk replayed on a clone is not available: compare the money before and after each action
            let mut e = EnvCore::new(cfg(Some(ci), version, k > 0));
            e.reset(&seed_from_int(88_000 + 100 * ci as u64 + k));
            let mut rng = Rng(0xBEEF ^ (ci as u64) << 8 ^ k);
            for step in 0..900 {
                if e.done {
                    break;
                }
                let a = random_action(&e, &mut rng);
                let what = format!("{} walk {k} step {step} ({:?}) {a:?}", CHALLENGES[ci].id, e.game.state);
                let o = e.obs();
                let dollars = e.game.dollars;
                // the shown price (undo l2: 2^x - 1)
                let un = |x: f32| 2f64.powf(x as f64) - 1.0;
                let expect: Option<(f64, &str)> = match &a {
                    // (a bought-and-used Hermit / Temperance moves money by its own effect: not compared)
                    Action::Buy(i) => {
                        let row = *i;
                        Some((-un(o.shop[row * F_SHOP + S_COST]), "buy"))
                    }
                    Action::SellJoker(i) => Some((un(o.jokers[i * F_JOKER + J_SELL]), "sell joker")),
                    Action::SellConsumable(i) => Some((un(o.consumables[i * F_CONS + CO_SELL]), "sell consumable")),
                    Action::Reroll => Some((-un(o.global[G_REROLL_COST]), "reroll")),
                    Action::OpenPack(i) => Some((-un(o.shop[(SHOP_PACK_ROW0 + i) * F_SHOP + S_COST]), "pack")),
                    _ => None,
                };
                let free_reroll = matches!(a, Action::Reroll) && e.game.free_rerolls > 0;
                if k > 0 && matches!(a, Action::Play(_)) && rng.below(100) < 93 {
                    if let Some(b) = e.game.blind.as_ref() {
                        e.game.chips = b.chips;
                    }
                }
                e.step(&a).unwrap_or_else(|err| panic!("{what}: legal action rejected: {err}"));
                if let Some((delta, kind)) = expect {
                    // a Credit-Card-style debt, a coupon (cost 0 on the shop row) and other money effects of the
                    // purchase itself (Egg / Gift Card / To-Do ... cannot fire on a purchase) are in the shown price
                    let moved = e.game.dollars - dollars;
                    if e.game.state != State::GameOver && !(free_reroll && kind == "reroll") {
                        // `buy` of a joker with an on-buy payout would break the equality; the joker set has none
                        assert!(
                            (moved - delta).abs() < 1e-4 * delta.abs().max(1.0),
                            "{what}: {kind}: the observation showed {delta} and the engine moved {moved}"
                        );
                        match kind {
                            "buy" => buys += 1,
                            "sell joker" | "sell consumable" => sells += 1,
                            "reroll" => rerolls += 1,
                            _ => packs += 1,
                        }
                    }
                }
            }
        }
    }
    eprintln!("price checks: {buys} buys, {sells} sells, {rerolls} rerolls, {packs} packs");
    assert!(buys > 200 && sells > 50 && rerolls > 100 && packs > 100, "the walks covered too little");
}

/// A plain episode cannot read a challenge: the same observations with and without the challenge keys in the config.
#[test]
fn a_plain_episode_reads_no_challenge_state() {
    for version in [4u8, 5] {
        let mut plain = cfg(None, version, true);
        plain.challenge = None;
        let mut a = EnvCore::new(plain.clone());
        let mut mix = plain.clone();
        // a challenge_mix that puts all its weight on "plain" draws no challenge
        let mut w = [0.0f64; N_CHALLENGES + 1];
        w[N_CHALLENGES] = 1.0;
        mix.challenge_mix = Some(w);
        let mut b = EnvCore::new(mix);
        for s in 0..4u64 {
            a.reset(&seed_from_int(9_000 + s));
            b.reset(&seed_from_int(9_000 + s));
            let mut ra = Rng(s + 1);
            let mut rb = Rng(s + 1);
            for step in 0..600 {
                if a.done || b.done {
                    assert_eq!(a.done, b.done, "step {step}");
                    break;
                }
                assert!(a.game.challenge.is_none() && b.game.challenge.is_none() && b.challenge.is_none());
                assert_eq!(obs_hash(&a), obs_hash(&b), "seed {s} step {step}");
                let x = random_action(&a, &mut ra);
                let y = random_action(&b, &mut rb);
                assert_eq!(format!("{x:?}"), format!("{y:?}"));
                a.step(&x).unwrap();
                b.step(&y).unwrap();
            }
        }
    }
}
