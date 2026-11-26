//! Board construction + best-hand scoring for the naneinf-frontier study
//! (`examples/frontier.rs`, `docs/NANEINF_FRONTIER.md`).
//!
//! A [`Board`] is a complete, directly-constructed scoring situation: the joker
//! row (editions, scaling state), the hand (played + held cards with
//! enhancements / editions / seals), the rest of the deck (for deck-derived
//! jokers), hand levels, held Planet cards (+ Observatory), and the few round
//! flags that scoring reads. [`Board::apply`] writes it into a real [`Game`]
//! (the same fields the engine-py `debug_build` helpers and the parity tests
//! write) and the score comes from the engine's own exact preview
//! ([`Game::preview_subset_list`], bit-equal to `Game::play`; see
//! `tests/preview_parity.rs`). Nothing here changes engine behaviour.
//!
//! The text form ([`Board::to_spec`] / [`Board::parse`]) is shared with the
//! LuaJIT oracle generator `tools/frontier/gen_vectors.lua`, so the same board
//! can be built in the real game code and compared bit-for-bit
//! (`tests/frontier_parity.rs`).
//!
//! Conventions: scoring uses the engine's LUCK-FREE preview (Lucky / Bloodstone
//! events trigger only when their probability is >= 1, Misprint scores its mean
//! 11.5); a board is therefore a deterministic ceiling, not a luck estimate.

use crate::card::{Card, Edition, Enhancement, Seal, Suit};
use crate::deck::{rank_from_letter, rank_letter, suit_from_letter, suit_letter};
use crate::game::{Game, JokerMeta, OwnedConsumable, State};
use crate::hand_eval::{HandType, HAND_TYPES};
use crate::jokers::Joker;
use crate::preview::{PlayPreview, PreviewMode, Subset};
use crate::scoring::HandLevels;
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// small text helpers
// ---------------------------------------------------------------------------

fn enh_key(e: Enhancement) -> &'static str {
    match e {
        Enhancement::None => "c_base",
        Enhancement::Bonus => "m_bonus",
        Enhancement::Mult => "m_mult",
        Enhancement::Wild => "m_wild",
        Enhancement::Glass => "m_glass",
        Enhancement::Steel => "m_steel",
        Enhancement::Stone => "m_stone",
        Enhancement::Gold => "m_gold",
        Enhancement::Lucky => "m_lucky",
    }
}

fn enh_from_key(s: &str) -> Enhancement {
    match s {
        "" | "-" | "c_base" => Enhancement::None,
        "m_bonus" => Enhancement::Bonus,
        "m_mult" => Enhancement::Mult,
        "m_wild" => Enhancement::Wild,
        "m_glass" => Enhancement::Glass,
        "m_steel" => Enhancement::Steel,
        "m_stone" => Enhancement::Stone,
        "m_gold" => Enhancement::Gold,
        "m_lucky" => Enhancement::Lucky,
        e => panic!("bad enhancement {e}"),
    }
}

fn ed_key(e: Option<Edition>) -> &'static str {
    match e {
        None => "-",
        Some(Edition::Foil) => "e_foil",
        Some(Edition::Holo) => "e_holo",
        Some(Edition::Polychrome) => "e_polychrome",
        Some(Edition::Negative) => "e_negative",
    }
}

fn ed_from_key(s: &str) -> Option<Edition> {
    match s {
        "" | "-" => None,
        "e_foil" | "foil" => Some(Edition::Foil),
        "e_holo" | "holo" => Some(Edition::Holo),
        "e_polychrome" | "polychrome" => Some(Edition::Polychrome),
        "e_negative" | "negative" => Some(Edition::Negative),
        e => panic!("bad edition {e}"),
    }
}

fn seal_key(s: Option<Seal>) -> &'static str {
    match s {
        None => "-",
        Some(Seal::Gold) => "Gold",
        Some(Seal::Red) => "Red",
        Some(Seal::Blue) => "Blue",
        Some(Seal::Purple) => "Purple",
    }
}

fn seal_from_key(s: &str) -> Option<Seal> {
    match s {
        "" | "-" => None,
        "Gold" => Some(Seal::Gold),
        "Red" => Some(Seal::Red),
        "Blue" => Some(Seal::Blue),
        "Purple" => Some(Seal::Purple),
        e => panic!("bad seal {e}"),
    }
}

/// `H_K:m_steel:e_foil:Red` (trailing fields optional).
pub fn card_to_spec(c: &Card) -> String {
    let mut s = format!("{}_{}", suit_letter(c.suit), rank_letter(c.id));
    if c.enhancement != Enhancement::None || c.edition.is_some() || c.seal.is_some() {
        s.push(':');
        s.push_str(enh_key(c.enhancement));
        if c.edition.is_some() || c.seal.is_some() {
            s.push(':');
            s.push_str(ed_key(c.edition));
            if c.seal.is_some() {
                s.push(':');
                s.push_str(seal_key(c.seal));
            }
        }
    }
    s
}

pub fn parse_card(spec: &str) -> Card {
    let p: Vec<&str> = spec.split(':').collect();
    let b = p[0].as_bytes();
    let mut c = Card::new(rank_from_letter(b[2] as char), suit_from_letter(b[0] as char));
    c.enhancement = enh_from_key(p.get(1).copied().unwrap_or(""));
    c.edition = ed_from_key(p.get(2).copied().unwrap_or(""));
    c.seal = seal_from_key(p.get(3).copied().unwrap_or(""));
    c
}

/// Comma list with `NxSPEC` run-length syntax; `-` or empty = no cards.
pub fn parse_cards(list: &str) -> Vec<Card> {
    let mut out = Vec::new();
    if list.is_empty() || list == "-" {
        return out;
    }
    for item in list.split(',') {
        let (n, spec) = match item.split_once('x') {
            Some((n, rest)) if n.chars().all(|c| c.is_ascii_digit()) && !n.is_empty() => {
                (n.parse::<usize>().unwrap(), rest)
            }
            _ => (1, item),
        };
        for _ in 0..n {
            out.push(parse_card(spec));
        }
    }
    out
}

/// Inverse of [`parse_cards`] (run-length encodes identical neighbours).
pub fn cards_to_spec(cards: &[Card]) -> String {
    if cards.is_empty() {
        return "-".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cards.len() {
        let s = card_to_spec(&cards[i]);
        let mut j = i + 1;
        while j < cards.len() && card_to_spec(&cards[j]) == s {
            j += 1;
        }
        if j - i > 1 {
            parts.push(format!("{}x{}", j - i, s));
        } else {
            parts.push(s);
        }
        i = j;
    }
    parts.join(",")
}

pub fn hand_type_from_name(name: &str) -> HandType {
    HAND_TYPES
        .iter()
        .copied()
        .find(|h| h.name().eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("bad hand type {name}"))
}

/// Planet center key for a hand type (`c_mercury` for Pair, ...).
pub fn planet_key(h: HandType) -> &'static str {
    crate::content::PLANETS
        .iter()
        .find(|p| p.config_json.contains(&format!("\"hand_type\":\"{}\"", h.name())))
        .map(|p| p.key)
        .unwrap_or_else(|| panic!("no planet for {}", h.name()))
}

// ---------------------------------------------------------------------------
// jokers
// ---------------------------------------------------------------------------

/// One joker of the row: key, edition and the scaling state the score reads.
#[derive(Clone, Debug, PartialEq)]
pub struct JokerSpec {
    pub key: String,
    pub edition: Option<Edition>,
    /// `ability.x_mult` override (Hologram, Constellation, Vampire, ...).
    pub x_mult: Option<f64>,
    /// `ability.mult` override (Green Joker, Ride the Bus, Flash Card, ...).
    pub mult: Option<f64>,
}

impl JokerSpec {
    pub fn new(key: &str) -> JokerSpec {
        JokerSpec { key: key.to_string(), edition: None, x_mult: None, mult: None }
    }
    pub fn ed(mut self, e: Edition) -> JokerSpec {
        self.edition = Some(e);
        self
    }
    pub fn xm(mut self, x: f64) -> JokerSpec {
        self.x_mult = Some(x);
        self
    }
    pub fn m(mut self, m: f64) -> JokerSpec {
        self.mult = Some(m);
        self
    }
    /// `j_key[@edition][#x=..][#m=..]`
    pub fn to_spec(&self) -> String {
        let mut s = self.key.clone();
        if let Some(e) = self.edition {
            s.push('@');
            s.push_str(&ed_key(Some(e))[2..]);
        }
        if let Some(x) = self.x_mult {
            s.push_str(&format!("#x={x}"));
        }
        if let Some(m) = self.mult {
            s.push_str(&format!("#m={m}"));
        }
        s
    }
    pub fn parse(spec: &str) -> JokerSpec {
        let mut parts = spec.split('#');
        let head = parts.next().unwrap();
        let (key, ed) = head.split_once('@').unwrap_or((head, ""));
        let mut j = JokerSpec::new(key);
        j.edition = ed_from_key(ed);
        for p in parts {
            if let Some(v) = p.strip_prefix("x=") {
                j.x_mult = Some(v.parse().unwrap());
            } else if let Some(v) = p.strip_prefix("m=") {
                j.mult = Some(v.parse().unwrap());
            } else {
                panic!("bad joker field {p}");
            }
        }
        j
    }
}

// ---------------------------------------------------------------------------
// the board
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Board {
    pub name: String,
    pub jokers: Vec<JokerSpec>,
    /// Joker slots (5 + negatives); read by Joker Stencil. 0 = max(5, jokers + 0).
    pub slots: usize,
    /// Cards in hand, played ones FIRST (positions 0..`played_n`).
    pub hand: Vec<Card>,
    pub played_n: usize,
    /// The draw pile (deck-derived jokers: Steel Joker, Stone, Driver's License,
    /// Erosion, Blue Joker ...).
    pub deck: Vec<Card>,
    /// Absolute hand levels (unlisted hands stay level 1).
    pub levels: Vec<(HandType, u32)>,
    /// Held Planet cards: (hand type of the planet, copies). Only score with
    /// Observatory.
    pub planets: Vec<(HandType, u32)>,
    pub observatory: bool,
    /// `hands_left` BEFORE the play (1 = the last hand: Dusk, Acrobat).
    pub hands_left: u32,
    pub discards_left: u32,
    pub ante: i32,
    pub dollars: f64,
    /// The Idol's card (rank id, suit); None = Ace of Spades (the default).
    pub idol: Option<(i32, Suit)>,
    /// Plasma Deck (balances chips and mult before the final multiply).
    pub plasma: bool,
}

impl Default for Board {
    fn default() -> Self {
        Board {
            name: String::new(),
            jokers: Vec::new(),
            slots: 0,
            hand: Vec::new(),
            played_n: 0,
            deck: Vec::new(),
            levels: Vec::new(),
            planets: Vec::new(),
            observatory: false,
            hands_left: 4,
            discards_left: 4,
            ante: 1,
            dollars: 0.0,
            idol: None,
            plasma: false,
        }
    }
}

fn fmt_levels(l: &[(HandType, u32)], sep: char) -> String {
    if l.is_empty() {
        return "-".into();
    }
    l.iter().map(|(h, n)| format!("{}{}{}", h.name(), sep, n)).collect::<Vec<_>>().join(";")
}

fn parse_levels(s: &str, sep: char) -> Vec<(HandType, u32)> {
    if s.is_empty() || s == "-" {
        return Vec::new();
    }
    s.split(';')
        .map(|it| {
            let (n, v) = it.split_once(sep).unwrap();
            (hand_type_from_name(n), v.parse().unwrap())
        })
        .collect()
}

impl Board {
    /// Number of joker slots the row sees (`G.jokers.config.card_limit`).
    pub fn slot_count(&self) -> usize {
        let neg = self.jokers.iter().filter(|j| j.edition == Some(Edition::Negative)).count();
        if self.slots > 0 { self.slots + neg } else { 5 + neg }
    }

    /// Tab-free single-line form: `name|jokers|played|held|deck|levels|planets|misc`.
    pub fn to_spec(&self) -> String {
        let jokers = if self.jokers.is_empty() {
            "-".to_string()
        } else {
            self.jokers.iter().map(|j| j.to_spec()).collect::<Vec<_>>().join("+")
        };
        let idol = match self.idol {
            None => "-".to_string(),
            Some((r, s)) => format!("{}_{}", suit_letter(s), rank_letter(r)),
        };
        let misc = format!(
            "obs={},hl={},dl={},ante={},idol={},slots={},deck={}",
            self.observatory as u8,
            self.hands_left,
            self.discards_left,
            self.ante,
            idol,
            self.slots,
            if self.plasma { "plasma" } else { "red" }
        );
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            self.name,
            jokers,
            cards_to_spec(&self.hand[..self.played_n]),
            cards_to_spec(&self.hand[self.played_n..]),
            cards_to_spec(&self.deck),
            fmt_levels(&self.levels, '='),
            fmt_levels(&self.planets, '*'),
            misc
        )
    }

    pub fn parse(line: &str) -> Board {
        let f: Vec<&str> = line.split('|').collect();
        assert_eq!(f.len(), 8, "bad board spec {line}");
        let mut b = Board { name: f[0].to_string(), ..Default::default() };
        if f[1] != "-" {
            b.jokers = f[1].split('+').map(JokerSpec::parse).collect();
        }
        let mut hand = parse_cards(f[2]);
        b.played_n = hand.len();
        hand.extend(parse_cards(f[3]));
        b.hand = hand;
        b.deck = parse_cards(f[4]);
        b.levels = parse_levels(f[5], '=');
        b.planets = parse_levels(f[6], '*');
        for kv in f[7].split(',') {
            let (k, v) = kv.split_once('=').unwrap();
            match k {
                "obs" => b.observatory = v == "1",
                "hl" => b.hands_left = v.parse().unwrap(),
                "dl" => b.discards_left = v.parse().unwrap(),
                "ante" => b.ante = v.parse().unwrap(),
                "slots" => b.slots = v.parse().unwrap(),
                "deck" => b.plasma = v == "plasma",
                "idol" => {
                    b.idol = if v == "-" {
                        None
                    } else {
                        Some((rank_from_letter(v.as_bytes()[2] as char), suit_from_letter(v.as_bytes()[0] as char)))
                    }
                }
                _ => panic!("bad misc key {k}"),
            }
        }
        b
    }

    /// A fresh `Game` sitting in `SelectingHand` of the Small Blind (no boss
    /// effect), the workspace [`Board::apply`] writes into.
    pub fn workspace() -> Game {
        let unlocked: HashSet<String> =
            crate::content::JOKERS.iter().map(|j| j.key.to_string()).collect();
        let mut g = Game::new_run_deck_staked("FRONTIER", None, unlocked, 1, 0);
        g.select_blind();
        assert_eq!(g.state, State::SelectingHand);
        // A NaN blind chip count can never be cleared, so no play ends the round.
        if let Some(b) = g.blind.as_mut() {
            b.chips = f64::NAN;
        }
        g
    }

    /// Overwrite the workspace game with this board. Idempotent: every field
    /// the board owns is rewritten, so one workspace can be reused for any
    /// number of boards.
    pub fn apply(&self, g: &mut Game) {
        g.jokers.clear();
        g.joker_meta.clear();
        let mut oops = 0;
        for (i, js) in self.jokers.iter().enumerate() {
            let mut j = Joker::by_key(&js.key).unwrap_or_else(|| panic!("unknown joker {}", js.key));
            j.edition = js.edition;
            j.sort_id = i as u64 + 1;
            if let Some(x) = js.x_mult {
                j.x_mult = x;
            }
            if let Some(m) = js.mult {
                j.mult = m;
            }
            if js.key == "j_oops" {
                oops += 1;
            }
            g.joker_meta.push(JokerMeta {
                key: js.key.clone(),
                base_cost: crate::item_gen::center_cost(&js.key),
                // The purchase edition feeds joker_cost / joker_sell_value
                // (Swashbuckler sums the other jokers' sell values).
                edition: js.edition.map(|e| match e {
                    crate::card::Edition::Foil => crate::item_gen::Edition::Foil,
                    crate::card::Edition::Holo => crate::item_gen::Edition::Holo,
                    crate::card::Edition::Polychrome => crate::item_gen::Edition::Polychrome,
                    crate::card::Edition::Negative => crate::item_gen::Edition::Negative,
                }),
                extra_value: 0.0,
                placeholder: false,
            });
            g.jokers.push(j);
        }
        g.joker_slots = self.slot_count() as i64;
        g.prob_normal = (1u64 << oops) as f64;
        g.hand = self.hand.clone();
        for (i, c) in g.hand.iter_mut().enumerate() {
            c.sort_id = 10_000 + i as u64;
            c.unique_val = 1.0 - (c.sort_id as f64) / 1603301.0;
        }
        g.deck.cards = self.deck.clone();
        for (i, c) in g.deck.cards.iter_mut().enumerate() {
            c.sort_id = 20_000 + i as u64;
            c.unique_val = 1.0 - (c.sort_id as f64) / 1603301.0;
        }
        g.discard_pile.clear();
        g.levels = HandLevels::default();
        for &(h, lvl) in &self.levels {
            let cur = g.levels.get(h).level as i32;
            g.levels.level_up(h, lvl as i32 - cur);
        }
        g.consumables.clear();
        for &(h, n) in &self.planets {
            for _ in 0..n {
                g.consumables.push(OwnedConsumable {
                    key: planet_key(h).to_string(),
                    negative: false,
                    extra_value: 0.0,
                    sort_id: 0,
                });
            }
        }
        if g.consumables.len() > g.consumable_slots {
            g.consumable_slots = g.consumables.len();
        }
        if self.observatory {
            g.item_ctx.used_vouchers.insert("v_observatory".to_string());
        } else {
            g.item_ctx.used_vouchers.remove("v_observatory");
        }
        g.hands_left = self.hands_left;
        g.discards_left = self.discards_left;
        g.hands_played_this_round = 0;
        g.hands_played_total = 0;
        g.ante = self.ante;
        g.dollars = self.dollars;
        g.idol_card = self.idol;
        g.hand_size = self.hand.len().max(8) as i64;
        g.deck_id = if self.plasma { 13 } else { 0 };
    }

    /// Luck-free preview of playing hand positions `pos`.
    pub fn preview(&self, g: &mut Game, pos: &[usize]) -> PlayPreview {
        self.apply(g);
        g.preview_play(pos, PreviewMode::LuckFree)
    }

    /// The same board with its hand sorted like the game sorts it and the
    /// best play moved to the front (`played_n` = its size), so `score_played`
    /// plays exactly [`Board::best_play`]'s choice. Used to hand a searched
    /// board (whose `played_n` is 0) to the oracle.
    pub fn with_best_play(&self, g: &mut Game) -> Board {
        let mut b = self.clone();
        crate::deck::sort_hand_desc(&mut b.hand);
        let (_, pos) = b.best_play(g);
        let played: Vec<Card> = pos.iter().map(|&i| b.hand[i]).collect();
        let held: Vec<Card> =
            (0..b.hand.len()).filter(|i| !pos.contains(i)).map(|i| b.hand[i]).collect();
        b.played_n = played.len();
        b.hand = played.into_iter().chain(held).collect();
        b
    }

    /// The board's own designated play (`played_n` first cards).
    pub fn score_played(&self, g: &mut Game) -> PlayPreview {
        let pos: Vec<usize> = (0..self.played_n).collect();
        self.preview(g, &pos)
    }

    /// Best play over every subset (1..=5 cards) of the hand, deduplicated by
    /// card multiset. Returns (preview, positions). Score order: the f64
    /// `score`; a tie on +inf is broken by chips*mult in log space.
    pub fn best_play(&self, g: &mut Game) -> (PlayPreview, Vec<usize>) {
        // The game keeps the hand sorted descending; scoring order of the
        // played cards is hand-position order, so sort like the game does.
        let mut b = self.clone();
        crate::deck::sort_hand_desc(&mut b.hand);
        b.apply(g);
        let subs = unique_subsets(&b.hand);
        let mut out = Vec::with_capacity(subs.len());
        g.preview_subset_list(&subs, &mut out);
        let mut best = (PlayPreview::default(), Vec::new());
        let mut best_key = f64::NEG_INFINITY;
        for (p, s) in out.iter().zip(subs.iter()) {
            if !p.valid {
                continue;
            }
            let k = log_score(p);
            if k > best_key {
                best_key = k;
                best = (*p, s.to_vec());
            }
        }
        best
    }
}

/// log10(chips) + log10(mult) of a preview: the overflow-safe ordering key.
pub fn log_score(p: &PlayPreview) -> f64 {
    if !p.valid || p.debuffed_hand {
        return f64::NEG_INFINITY;
    }
    p.chips.max(1e-9).log10() + p.mult.max(1e-9).log10()
}

/// Compact identity of a card (rank, suit, enhancement, edition, seal): two
/// cards with equal codes score identically in any position.
pub fn card_code(c: &Card) -> u32 {
    let e = match c.edition {
        None => 0,
        Some(Edition::Foil) => 1,
        Some(Edition::Holo) => 2,
        Some(Edition::Polychrome) => 3,
        Some(Edition::Negative) => 4,
    };
    let s = match c.seal {
        None => 0,
        Some(Seal::Gold) => 1,
        Some(Seal::Red) => 2,
        Some(Seal::Blue) => 3,
        Some(Seal::Purple) => 4,
    };
    (c.id as u32) | ((c.suit as u32) << 4) | ((c.enhancement as u32) << 6) | (e << 10) | (s << 13)
}

/// All subsets of 1..=5 hand positions, one per distinct card multiset (cards
/// are compared by [`card_code`], so identical cards collapse). The hand is
/// expected to be in game order (sorted descending), so positions ascending =
/// scoring order.
pub fn unique_subsets(hand: &[Card]) -> Vec<Subset> {
    let n = hand.len();
    let codes: Vec<u32> = hand.iter().map(card_code).collect();
    let mut seen: HashSet<[u32; 5]> = HashSet::new();
    let mut out = Vec::new();
    let mut idx = [0usize; 5];
    fn rec(
        depth: usize,
        start: usize,
        n: usize,
        codes: &[u32],
        idx: &mut [usize; 5],
        seen: &mut HashSet<[u32; 5]>,
        out: &mut Vec<Subset>,
    ) {
        if depth > 0 {
            let mut k = [u32::MAX; 5];
            for d in 0..depth {
                k[d] = codes[idx[d]];
            }
            k[..depth].sort_unstable();
            if seen.insert(k) {
                out.push(Subset::from_positions(&idx[..depth]).unwrap());
            }
        }
        if depth == 5 {
            return;
        }
        for i in start..n {
            idx[depth] = i;
            rec(depth + 1, i + 1, n, codes, idx, seen, out);
        }
    }
    rec(0, 0, n, &codes, &mut idx, &mut seen, &mut out);
    out
}

/// log10 of the final score, `inf` when the double overflowed (the game shows
/// "naneinf").
pub fn log10_score(p: &PlayPreview) -> f64 {
    if p.score.is_finite() { p.score.max(1.0).log10() } else { f64::INFINITY }
}
