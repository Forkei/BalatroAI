//! Differential proof: `hand_fast::fast_eval` (allocation-free, used by the
//! score preview) is identical to `hand_eval::evaluate_poker_hand` — top
//! hand type, the `contains` set, and the full group lists (content AND
//! order) for every hand type — on the LuaJIT hand fixture and on millions
//! of random hands over every `EvalContext` flag combination.

use balatro_engine::card::{Card, Enhancement, Suit};
use balatro_engine::hand_eval::{evaluate_poker_hand, EvalContext, HandKinds, HAND_TYPES};
use balatro_engine::hand_fast::fast_eval;

fn check(hand: &[Card], ctx: EvalContext, what: &str) {
    let want = evaluate_poker_hand(hand, ctx);
    let got = fast_eval(hand, ctx);
    assert_eq!(want.top, Some(got.top), "{what}: top");
    for h in HAND_TYPES {
        let w: Vec<Vec<usize>> = want.groups(h).to_vec();
        let g: Vec<Vec<usize>> = got.groups(h).iter().map(|g| g.to_vec()).collect();
        assert_eq!(w, g, "{what}: groups for {}", h.name());
        assert_eq!(want.contains(h), got.contains(h), "{what}: contains {}", h.name());
    }
    assert_eq!(HandKinds::from(&want), got.kinds(), "{what}: kinds");
}

fn parse_suit(s: &str) -> Suit {
    match s {
        "S" => Suit::Spades,
        "H" => Suit::Hearts,
        "C" => Suit::Clubs,
        "D" => Suit::Diamonds,
        _ => panic!("bad suit {s}"),
    }
}

fn parse_enh(s: &str) -> Enhancement {
    match s {
        "N" => Enhancement::None,
        "W" => Enhancement::Wild,
        "S" => Enhancement::Stone,
        "B" => Enhancement::Bonus,
        "M" => Enhancement::Mult,
        "G" => Enhancement::Glass,
        "T" => Enhancement::Steel,
        "O" => Enhancement::Gold,
        "L" => Enhancement::Lucky,
        _ => panic!("bad enhancement {s}"),
    }
}

#[test]
fn fast_eval_matches_fixture_rows() {
    let fixture = include_str!("fixtures/hand_eval_vectors.tsv");
    let mut n = 0;
    for line in fixture.lines().filter(|l| l.starts_with("H\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        let flags = f[1].as_bytes();
        let ctx = EvalContext {
            four_fingers: flags[0] == b'1',
            shortcut: flags[1] == b'1',
            smeared: flags[2] == b'1',
        };
        let hand: Vec<Card> = f[2]
            .split(',')
            .enumerate()
            .map(|(i, cs)| {
                let p: Vec<&str> = cs.split(':').collect();
                let mut c = Card::new(p[0].parse().unwrap(), parse_suit(p[1]));
                c.enhancement = parse_enh(p[2]);
                c.debuff = p[3] == "1";
                c.unique_val = (i + 1) as f64;
                c
            })
            .collect();
        check(&hand, ctx, &format!("fixture row {n}: {}", f[2]));
        // Cross-check against the fixture's own expectation too.
        let got = fast_eval(&hand, ctx);
        assert_eq!(got.top.name(), f[3], "fixture row {n}: top vs oracle");
        n += 1;
    }
    assert_eq!(n, 3019);
}

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_card(r: &mut XorShift, mode: u64, uid: usize) -> Card {
    // Mode shapes the rank/suit distribution so pairs, trips, flushes and
    // straights are common (uniform hands are almost always High Card).
    let (id, suit) = match mode {
        0 => (2 + r.below(13) as i32, r.below(4)),
        1 => (2 + r.below(3) as i32, r.below(4)), // many same-rank groups
        2 => (2 + r.below(13) as i32, r.below(2)), // many flushes
        3 => (9 + r.below(6) as i32, r.below(4)), // broadway straights, aces
        _ => (2 + r.below(6) as i32, r.below(4)), // low straights / wheel
    };
    let suit = match suit {
        0 => Suit::Spades,
        1 => Suit::Hearts,
        2 => Suit::Clubs,
        _ => Suit::Diamonds,
    };
    let mut c = Card::new(id, suit);
    c.enhancement = match r.below(14) {
        0 => Enhancement::Wild,
        1 => Enhancement::Stone,
        2 => Enhancement::Bonus,
        3 => Enhancement::Mult,
        4 => Enhancement::Glass,
        5 => Enhancement::Lucky,
        _ => Enhancement::None,
    };
    c.debuff = r.below(8) == 0;
    c.vampired = r.below(25) == 0;
    // Distinct unique_val / sort tiebreakers (creation order), but shuffled
    // so the "highest card" tie-break is exercised.
    c.unique_val = 1.0 - (r.below(1_000_000) as f64 + uid as f64 * 1e-7) / 1_603_301.0;
    c.suit_nominal_original = if r.below(4) == 0 {
        Suit::Hearts.suit_nominal_original()
    } else {
        c.suit.suit_nominal_original()
    };
    c
}

#[test]
fn fast_eval_matches_on_random_hands() {
    let mut r = XorShift(0x9E37_79B9_7F4A_7C15);
    let mut total = 0u64;
    let mut by_type = [0u64; 12];
    let n_iter: u64 = std::env::var("FAST_EVAL_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000_000);
    for it in 0..n_iter {
        let len = 1 + r.below(5) as usize;
        let mode = r.below(5);
        let hand: Vec<Card> = (0..len).map(|i| random_card(&mut r, mode, i)).collect();
        // Every flag combination for every hand (8 per hand).
        for flags in 0..8u8 {
            let ctx = EvalContext {
                four_fingers: flags & 1 != 0,
                shortcut: flags & 2 != 0,
                smeared: flags & 4 != 0,
            };
            check(&hand, ctx, &format!("random iter {it} flags {flags}"));
            total += 1;
        }
        let t = fast_eval(&hand, EvalContext::default()).top;
        by_type[t.index()] += 1;
    }
    eprintln!("fast_eval differential: {total} (hand, ctx) pairs; top-type histogram (default ctx):");
    for h in HAND_TYPES {
        eprintln!("  {:16} {}", h.name(), by_type[h.index()]);
    }
    // Every reachable hand type must have been exercised.
    for h in HAND_TYPES {
        assert!(by_type[h.index()] > 0, "hand type {} never produced", h.name());
    }
    assert!(total >= 8 * n_iter);
}
