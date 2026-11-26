//! Capacity study for env revision 5 (the development log section 22): how many hand cards,
//! jokers, consumables and Voucher-Tag vouchers do real boards hold, and how much of the play the
//! old (revision 3 / 4) and the new (revision 5) token rows would clip?
//!
//! Two self-play samples, every game in endless mode, the 15 decks and 8 stakes in rotation, every unlock available:
//!   * natural: scripted play + uniform / category-weighted random legal actions (what the
//!     golden-digest policy does), money as the game gives it;
//!   * stress: the same, but the agent is rich ($300 floor at every shop), buys nearly everything it
//!     sees and rarely sells, blinds are cleared at once most of the time so games run deep
//!     (ante 20+) and boards fill up: Negative-edition jokers and consumables, hand-size vouchers
//!     and tags, Voucher tags (skips with the skip-tag policy `skip_p`) accumulate as far as the
//!     game lets them. This is an upper bound on what any policy builds, not a distribution of
//!     what a trained one will.
//! A sample counts every STATE (every env step), so "share of states clipped" is per decision.
//!
//! Run: cargo run --release --example capacity_study -- [games_per_sample] [threads]

use balatro_engine::game::State;
use balatro_engine::solver;
use balatro_env::core::{seed_from_int, Action, EnvConfig, EnvCore, UnlockMode};
use balatro_env::spec::*;
use std::sync::Mutex;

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
        (self.next() % n.max(1) as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Default, Clone)]
struct Stats {
    games: u64,
    states: u64,
    max_ante: i32,
    // maxima over the sample
    max_hand: usize,
    max_jokers: usize,
    max_cons: usize,
    max_extra_vouchers: usize,
    max_pack: usize,
    max_shop_cards: usize,
    max_tokens: usize,
    // histogram of per-state values (index = value, last bucket = overflow)
    hand: Vec<u64>,
    jokers: Vec<u64>,
    cons: Vec<u64>,
    vouchers: Vec<u64>,
    tokens: Vec<u64>,
    // joker slots / consumable slots the game offered (the slot count, not the cards)
    max_joker_slots: usize,
    max_cons_slots: usize,
    max_hand_size: usize,
}

const H: usize = 80;

impl Stats {
    fn new() -> Stats {
        Stats { hand: vec![0; H], jokers: vec![0; H], cons: vec![0; H], vouchers: vec![0; H], tokens: vec![0; 200], ..Default::default() }
    }
    fn add(&mut self, o: &Stats) {
        self.games += o.games;
        self.states += o.states;
        self.max_ante = self.max_ante.max(o.max_ante);
        self.max_hand = self.max_hand.max(o.max_hand);
        self.max_jokers = self.max_jokers.max(o.max_jokers);
        self.max_cons = self.max_cons.max(o.max_cons);
        self.max_extra_vouchers = self.max_extra_vouchers.max(o.max_extra_vouchers);
        self.max_pack = self.max_pack.max(o.max_pack);
        self.max_shop_cards = self.max_shop_cards.max(o.max_shop_cards);
        self.max_tokens = self.max_tokens.max(o.max_tokens);
        self.max_joker_slots = self.max_joker_slots.max(o.max_joker_slots);
        self.max_cons_slots = self.max_cons_slots.max(o.max_cons_slots);
        self.max_hand_size = self.max_hand_size.max(o.max_hand_size);
        for (a, b) in [(&mut self.hand, &o.hand), (&mut self.jokers, &o.jokers), (&mut self.cons, &o.cons), (&mut self.vouchers, &o.vouchers), (&mut self.tokens, &o.tokens)] {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }
    fn share_above(h: &[u64], cap: usize) -> f64 {
        let tot: u64 = h.iter().sum();
        let above: u64 = h.iter().skip(cap + 1).sum();
        above as f64 / tot.max(1) as f64
    }
}

fn pick_action(e: &EnvCore, rng: &mut Rng, stress: bool, skip_p: f64) -> Action {
    use balatro_engine::game::BlindKind;
    let g = &e.game;
    let p_uniform = if g.state == State::SelectingHand { 0.02 } else { 0.1 };
    if rng.unit() >= p_uniform {
        match g.state {
            State::BlindSelect => {
                if skip_p > 0.0 && rng.unit() < skip_p && e.legal_actions().contains(&Action::SkipBlind) {
                    return Action::SkipBlind;
                }
                return Action::SelectBlind;
            }
            State::RoundEval => return Action::CashOut,
            State::SelectingHand => {
                let (subset, est) = solver::best_play(&g.hand, &g.levels, g.eval_ctx());
                let need = g.blind.as_ref().map(|b| (b.chips - g.chips).max(0.0)).unwrap_or(0.0) / g.hands_left.max(1) as f64;
                if g.discards_left > 0 && g.hands_left > 1 && est < need && rng.unit() < 0.8 {
                    let mut idx: Vec<usize> = (0..g.hand.len().min(8)).filter(|i| !subset.contains(i)).collect();
                    idx.truncate(5);
                    if !idx.is_empty() {
                        let a = Action::Discard(idx);
                        if e.validate(&a).is_ok() {
                            return a;
                        }
                    }
                }
                let a = Action::Play(subset);
                if e.validate(&a).is_ok() {
                    return a;
                }
            }
            _ => {}
        }
    }
    let legal = e.legal_actions();
    let _ = BlindKind::Small;
    let weight = |a: &Action| -> f64 {
        match (g.state, a) {
            (State::Shop, Action::EndShop) => if stress { 0.15 } else { 1.5 },
            (State::Shop, Action::Buy(_)) => if stress { 30.0 } else { 14.0 },
            (State::Shop, Action::BuyAndUse(_)) => 1.0,
            (State::Shop, Action::OpenPack(_)) => if stress { 10.0 } else { 4.0 },
            (State::Shop, Action::Reroll) => if stress { 4.0 } else { 1.5 },
            (State::Shop, Action::SellJoker(_)) => if stress { 0.005 } else { 0.15 },
            (State::Shop, Action::SellConsumable(_)) => if stress { 0.01 } else { 0.2 },
            (State::Shop, Action::UseConsumable(..)) => if stress { 0.05 } else { 1.0 },
            (State::Shop, Action::MoveJoker(..)) => 0.02,
            (State::PackOpen, Action::PickPackCard(..)) => 5.0,
            (State::PackOpen, Action::SkipPack) => 0.5,
            (State::PackOpen, Action::UseConsumable(..)) => if stress { 0.05 } else { 0.5 },
            (State::PackOpen, Action::SellJoker(_) | Action::SellConsumable(_)) => 0.01,
            (State::PackOpen, Action::MoveJoker(..)) => 0.01,
            (State::SelectingHand, Action::Play(_)) => 0.02,
            (State::SelectingHand, Action::Discard(_)) => 0.02,
            (State::SelectingHand, Action::UseConsumable(..)) => if stress { 0.1 } else { 0.5 },
            (State::SelectingHand, Action::Reach(..)) => 0.0,
            _ => 0.005,
        }
    };
    let total: f64 = legal.iter().map(weight).sum();
    let mut t = rng.unit() * total;
    for a in &legal {
        t -= weight(a);
        if t <= 0.0 {
            return a.clone();
        }
    }
    legal.last().unwrap().clone()
}

fn run_game(n: u64, stress: bool, hoard: bool, st: &mut Stats) {
    let mut cfg = EnvConfig::default().with_obs_version(5);
    cfg.endless = true;
    cfg.max_steps = if stress { 4000 } else { 1500 };
    cfg.deck = (n % 15) as u8;
    cfg.stake = 1 + (n / 15 % 8) as u8;
    cfg.unlock_mode = UnlockMode::Full;
    if hoard {
        // a Negative Perkeo (a Negative copy of a random consumable at every shop exit) and two
        // consumables to copy: the route to consumable hoards the audit names
        use balatro_engine::start_kit::{KitJoker, StartKit};
        let kit = StartKit {
            jokers: vec![KitJoker { key: "j_perkeo".to_string(), edition: Some(balatro_engine::item_gen::Edition::Negative), eternal: false, pinned: false }],
            consumables: vec!["c_pluto".to_string(), "c_mercury".to_string()],
            vouchers: vec![],
            dollars: 0.0,
        };
        cfg.start_kit = Some(balatro_env::kit::KitConfig::Explicit(kit));
    }
    let seed = seed_from_int(0xC0DE_0000 + n * 7919 + if stress { 1 << 40 } else { 0 } + if hoard { 1 << 41 } else { 0 });
    let mut e = EnvCore::new(cfg);
    e.reset(&seed);
    let mut rng = Rng(0xABCD_EF00_u64 ^ n.wrapping_mul(0x9E37_79B9));
    let skip_p = if stress { 0.5 } else { 0.0 };
    st.games += 1;
    while !e.done {
        if stress {
            // rich agent; most rounds are cleared at once (the blind requirement is zeroed) so the run goes deep
            if e.game.state == State::Shop && e.game.dollars < 300.0 {
                e.game.dollars = 300.0;
            }
            if e.game.state == State::SelectingHand && rng.unit() < 0.15 {
                if let Some(b) = e.game.blind.as_mut() {
                    b.chips = 0.0;
                }
            }
        }
        let g = &e.game;
        // record this state
        st.states += 1;
        st.max_ante = st.max_ante.max(g.ante);
        let h = g.hand.len();
        let j = g.jokers.len();
        let c = g.consumables.len();
        let v = g.shop.as_ref().map(|s| s.extra_vouchers.len()).unwrap_or(0);
        st.max_hand = st.max_hand.max(h);
        st.max_jokers = st.max_jokers.max(j);
        st.max_cons = st.max_cons.max(c);
        st.max_extra_vouchers = st.max_extra_vouchers.max(v);
        st.max_joker_slots = st.max_joker_slots.max(g.joker_slots.max(0) as usize);
        st.max_cons_slots = st.max_cons_slots.max(g.consumable_slots);
        st.max_hand_size = st.max_hand_size.max(g.hand_limit());
        if let Some(p) = &g.pack {
            st.max_pack = st.max_pack.max(p.cards.len());
        }
        if let Some(s) = &g.shop {
            st.max_shop_cards = st.max_shop_cards.max(s.jokers.len());
        }
        st.hand[h.min(H - 1)] += 1;
        st.jokers[j.min(H - 1)] += 1;
        st.cons[c.min(H - 1)] += 1;
        st.vouchers[v.min(H - 1)] += 1;
        let o = e.obs();
        // present tokens of the revision-5 layout (hand, jokers, consumables, shop, pack rows + global)
        let present = (0..MAX_HAND).filter(|&k| o.hand[k * F_CARD + C_PRESENT] > 0.5).count()
            + (0..HAND_X5).filter(|&k| o.x5[X5_HAND + k * F_CARD + C_PRESENT] > 0.5).count()
            + (0..MAX_JOKERS).filter(|&k| o.jokers[k * F_JOKER + J_PRESENT] > 0.5).count()
            + (0..JOK_X5).filter(|&k| o.x5[X5_JOKERS + k * F_JOKER + J_PRESENT] > 0.5).count()
            + (0..MAX_CONS).filter(|&k| o.consumables[k * F_CONS + CO_PRESENT] > 0.5).count()
            + (0..CONS_X5).filter(|&k| o.x5[X5_CONS + k * F_CONS + CO_PRESENT] > 0.5).count()
            + (0..N_SHOP).filter(|&k| o.shop[k * F_SHOP + S_PRESENT] > 0.5).count()
            + (0..VOUCH_X5).filter(|&k| o.x5[X5_SHOP + k * F_SHOP + S_PRESENT] > 0.5).count()
            + (0..MAX_PACK).filter(|&k| o.pack[k * F_CARD + C_PRESENT] > 0.5).count()
            + 1;
        st.max_tokens = st.max_tokens.max(present);
        st.tokens[present.min(199)] += 1;
        let a = pick_action(&e, &mut rng, stress, skip_p);
        if e.step(&a).is_err() {
            break;
        }
    }
}

fn report(name: &str, s: &Stats) {
    println!("\n== {name}: {} games, {} states, max ante {} ==", s.games, s.states, s.max_ante);
    println!(
        "max hand {} (hand size {}), jokers {} (slots {}), consumables {} (slots {}), extra vouchers in one shop {}, pack cards {}, shop cards {}, present tokens {}",
        s.max_hand, s.max_hand_size, s.max_jokers, s.max_joker_slots, s.max_cons, s.max_cons_slots, s.max_extra_vouchers, s.max_pack, s.max_shop_cards, s.max_tokens
    );
    let pct = |x: f64| format!("{:8.3}%", x * 100.0);
    println!("share of states with MORE than the capacity (a clipped state loses at least one row):");
    for (label, h, caps) in [
        ("hand cards", &s.hand, vec![HAND_WINDOW, MAX_HAND, 24, MAX_HAND_R5]),
        ("jokers", &s.jokers, vec![MAX_JOKERS, MAX_JOKERS_R5, 20, 24]),
        ("consumables", &s.cons, vec![MAX_CONS, MAX_CONS_R5, 12, 16]),
        ("Voucher-Tag vouchers", &s.vouchers, vec![N_EXTRA_VOUCHER_ROWS, 4, MAX_EXTRA_VOUCHERS_R5]),
    ] {
        let cells: Vec<String> = caps.iter().map(|&c| format!("> {c:>2}: {}", pct(Stats::share_above(h, c)))).collect();
        println!("  {label:<22}{}", cells.join("   "));
    }
    let tot: u64 = s.tokens.iter().sum();
    let mut cum = 0u64;
    let mut line = String::from("present tokens per state, percentiles:");
    for q in [0.5, 0.9, 0.99, 0.999, 1.0] {
        let mut k = 0;
        cum = 0;
        while k < s.tokens.len() && (cum as f64) < q * tot as f64 - 1e-9 {
            cum += s.tokens[k];
            k += 1;
        }
        line += &format!(" p{}={}", q * 100.0, k.saturating_sub(1));
    }
    let _ = cum;
    println!("{line}");
    for (label, k) in [("45 (r3/r4 total)", 45usize), ("32", 32), ("64", 64)] {
        println!("  states with more than {label} tokens: {}", pct(Stats::share_above(&s.tokens, k)));
    }
    for (label, h) in [("hand", &s.hand), ("jokers", &s.jokers), ("consumables", &s.cons), ("vouchers", &s.vouchers)] {
        let tail: Vec<String> = h.iter().enumerate().rev().filter(|(_, &x)| x > 0).take(4).map(|(i, x)| format!("{i}:{x}")).collect();
        println!("  top of the {label} histogram (count: states): {}", tail.join("  "));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1500);
    let threads: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    for (name, stress, hoard) in [
        ("natural self-play", false, false),
        ("stress self-play (rich, buys everything, deep)", true, false),
        ("hoard self-play (stress + a Negative Perkeo from the start)", true, true),
    ] {
        let total = Mutex::new(Stats::new());
        std::thread::scope(|sc| {
            for t in 0..threads {
                let total = &total;
                sc.spawn(move || {
                    let mut st = Stats::new();
                    let mut n = t;
                    while n < games {
                        run_game(n, stress, hoard, &mut st);
                        n += threads;
                    }
                    total.lock().unwrap().add(&st);
                });
            }
        });
        report(name, &total.lock().unwrap());
    }
}
