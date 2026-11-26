//! The parameter registry: every tunable number of the ESP is a named `f32` with
//! a default, a plausible range and a one-line meaning. Black-box tuners drive
//! it through [`Params::from_slice`] / [`Params::from_text`]; nothing else in the
//! crate holds a magic constant that matters (structural constants such as the
//! 8 slots the env can name are `const`s next to their use).

macro_rules! params {
    ($( $name:ident = $def:expr, $lo:expr, $hi:expr, $doc:expr; )*) => {
        /// Index of every parameter (`P::Name as usize`).
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub enum P { $( $name ),* }

        /// Name, default, range and meaning of every parameter, in index order.
        pub const SPECS: &[Spec] = &[ $( Spec { name: stringify!($name), default: $def, lo: $lo, hi: $hi, doc: $doc } ),* ];
    };
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    pub default: f32,
    pub lo: f32,
    pub hi: f32,
    pub doc: &'static str,
}

params! {
    // ---- in-round play ------------------------------------------------------
    PlayKind = 2.0, 0.0, 2.0, "tactician: 0 best preview (never discards), 1 lookahead over redraws, 2 rollouts";
    KWorlds = 8.0, 2.0, 32.0, "sampled worlds per tactician decision";
    KWorldsLast = 24.0, 0.0, 96.0, "worlds for the decision on the LAST hand of a round with discards left and no certain clear (0 = same as KWorlds): there the discard-or-play call decides the blind";
    DiscardMinPace = 0.0, 0.0, 2.0, "with a play on pace (best >= remaining/hands) never discard if this is 1";
    // ---- build adequacy -----------------------------------------------------
    HitFactor = 0.8, 0.3, 1.5, "fraction of hands that land a typical clean scoring play";
    BossPace = 0.0, 0.0, 1.5, "weight of the boss's pace factor (Flint halving, Water, Eye, suit / face debuffs ...) in build adequacy (0 = ignore)";
    BossHands = 0.0, 0.0, 1.5, "weight of the hands a boss leaves (The Needle: one) in build adequacy (0 = ignore)";
    // ---- economy -------------------------------------------------------------
    ReserveBase = 0.0, 0.0, 25.0, "dollars to keep after shopping in ante 1";
    ReservePerAnte = 5.0, 0.0, 10.0, "extra reserve per ante (interest: $1 per $5 up to the cap)";
    ReserveLateRounds = 9.0, 0.0, 24.0, "reserve fades linearly when fewer than this many rounds remain";
    DipCost = 0.35, 0.0, 1.5, "value penalty per dollar a purchase dips below the reserve";
    AdeqSpend = 1.2, 0.0, 4.0, "below this adequacy the reserve shrinks proportionally (money has no value if the run dies)";
    HorizonCap = 10.0, 3.0, 24.0, "cap on the rounds that income / growth is counted over";
    // ---- joker value ----------------------------------------------------------
    DollarPerLn = 55.0, 5.0, 150.0, "dollars of value per unit of ln typical-score gain";
    EconWeight = 0.45, 0.1, 1.5, "weight of a joker's per-round income x horizon";
    EconFade = 0.15, 0.0, 0.4, "income value fades by this fraction per ante after ante 1 (money converts to power less and less)";
    CalcAnteGain = 0.35, 0.0, 0.6, "the calculator part of a joker's value grows by this fraction per ante (late antes need score)";
    ScaleLv1 = 3.0, 0.0, 15.0, "unseen value of a growth-class-1 joker (dollars)";
    ScaleLv2 = 7.0, 0.0, 30.0, "unseen value of a growth-class-2 joker";
    ScaleLv3 = 14.0, 0.0, 50.0, "unseen value of a growth-class-3 joker";
    ScaleDecay = 0.12, 0.0, 0.5, "growth value fades by this fraction per ante after ante 2";
    UtilLv1 = 2.0, 0.0, 10.0, "unseen value of a utility-class-1 joker";
    UtilLv2 = 5.0, 0.0, 20.0, "unseen value of a utility-class-2 joker";
    UtilLv3 = 11.0, 0.0, 40.0, "unseen value of a utility-class-3 joker";
    BadPenalty = 6.0, 0.0, 30.0, "value lost per negative utility class (destructive jokers)";
    DecayWeight = 1.0, 0.0, 1.0, "how much a decaying joker's calculator value is cut to the rounds it lasts over the horizon (Ice Cream, Popcorn, Seltzer, Ramen, Gros Michel; 0 = ignore decay)";
    XmultBonus = 10.0, 0.0, 30.0, "unseen dollars for an xmult joker (knowledge::score_kind 2): its ln-gain keeps pace with the requirement, a flat one's does not";
    FlatFade = 0.1, 0.0, 0.2, "calculator value of a flat +chips / +mult joker fades by this fraction per ante after ante 1 (floor 0.3)";
    ShopStateFrac = 0.6, 0.3, 1.0, "factor on the calculator value of jokers the shop state flatters (Banner with every discard left, Blue Joker with the full deck)";
    MinJokerValue =0.5, -5.0, 10.0, "never buy a joker whose total value is below this";
    // ---- slots, swaps, stickers -----------------------------------------------
    SlotOpportunity = 3.0, 0.0, 15.0, "extra surplus a purchase into the LAST free slot must have";
    SwapMargin = 10.0, 0.0, 20.0, "extra surplus needed to sell a joker to make room";
    SellWeakBelow = -2.0, -20.0, 5.0, "sell an owned joker whose value is below this";
    EternalPenalty = 8.0, 0.0, 40.0, "value lost for a permanent slot commitment (eternal)";
    PerishFrac = 0.4, 0.0, 1.0, "fraction of a joker's value kept when perishable (5 rounds)";
    RentalDollars = 3.0, 0.0, 6.0, "rental upkeep per round";
    // ---- vouchers, packs --------------------------------------------------------
    VoucherTier0 = 16.0, 0.0, 40.0, "value of a tier-0 voucher (slots, hands, hand size, -ante)";
    VoucherTier1 = 14.0, 0.0, 30.0, "value of a tier-1 voucher (Overstock, Wasteful, Clearance Sale, Reroll Surplus, Seed Money ...; at 10 = the $10 price none was ever bought)";
    VoucherTier2 = 5.0, 0.0, 20.0, "value of a tier-2 voucher";
    VoucherTier3 = 0.0, 0.0, 10.0, "value of a tier-3 voucher";
    GlyphValue = 5.0, -1.0, 40.0, "value of Hieroglyph / Petroglyph (-1 ante, but -1 hand / -1 discard every round for the rest of the run); -1 = their tier-0 value. v3: 5, below the $10 price, so they are not bought: a scoring-bound run cannot spare a hand in every remaining round";
    PackCelestial = 7.0, 0.0, 25.0, "value of a normal Celestial pack (best planet)";
    PackBuffoon = 9.0, 0.0, 30.0, "value of a normal Buffoon pack when a slot is free";
    BuffoonFullFrac = 0.35, 0.0, 1.0, "share of PackBuffoon a Buffoon pack keeps when every joker slot is full (its jokers can only come in by a swap)";
    PackArcana = 5.0, 0.0, 25.0, "value of a normal Arcana pack";
    PackSpectral = 4.0, 0.0, 25.0, "value of a normal Spectral pack";
    PackStandard = 2.5, 0.0, 15.0, "value of a normal Standard pack";
    PackSizeBonus = 0.5, 0.0, 1.0, "extra value per extra pick of a jumbo / mega pack";
    StdCardMin = 2.6, 0.0, 6.0, "take a Standard-pack card whose deck value is at least this";
    PlanetFocus = 1.0, 0.0, 4.0, "planet value x (1 + this x the hand type's share of hands played): commit levels to the main hand";
    PlanetMinGain = 0.0, 0.0, 10.0, "buy a shop planet if its value beats price by this (v3: 0, was 1)";
    PlanetAnteGain = 1.0, 0.0, 1.0, "share of the jokers' per-ante growth (CalcAnteGain) that a planet's dollar value also gets (0 = planets priced at the ante-1 rate; 1 = like a joker: a level is permanent board power too)";
    CelestialCalc = 0.0, 0.0, 2.0, "0: a Celestial pack is worth the PackCelestial table; > 0: this x the expected value of its pick(s), computed from the planet values of the pool it can show (Telescope forces the most played hand's planet)";
    // ---- reroll ------------------------------------------------------------------
    RichDiscount = 0.0, 0.0, 1.0, "fraction of a price that counts as free when it is paid from money above reserve + RichLeeway (idle cash buys power)";
    RichLeeway = 10.0, 0.0, 40.0, "dollars above the reserve that stay untouched before the rich discount applies";
    RichReroll = 0.0, 0.0, 100.0, "reroll whatever the board's adequacy while money after the reroll exceeds the reserve by this many dollars (0 = off)";
    RerollMaxPerShop =4.0, 0.0, 12.0, "rerolls per shop visit";
    RerollSpare = 6.0, 0.0, 30.0, "dollars above reserve + cost needed before rerolling";
    RerollBoardLimit = 1.6, 0.0, 6.0, "reroll only while the board is weaker than this x the next boss requirement ratio";
    RerollFreeSlotAnte = 3.0, 1.0, 8.0, "up to this ante a free joker slot justifies rerolling";
    // ---- blind skip ----------------------------------------------------------------
    SkipShopValue = 9.0, 0.0, 30.0, "value of the shop visit a skip forfeits";
    SkipMargin = 6.0, 0.0, 30.0, "skip only if the tag beats payout + shop value by this";
    SkipMinAdequacy = 1.5, 0.0, 6.0, "board adequacy needed before skipping a blind";
    TagOther = 1.0, 0.0, 3.0, "scale on the value of the 16 pack / edition / joker / voucher tags (0 = never skip for them)";
    TagJuggle = 4.0, 0.0, 15.0, "value of +3 hand size next round";
    // ---- consumables / packs targets -----------------------------------------------
    HermitMinMoney = 12.0, 0.0, 40.0, "use The Hermit when money is at least this";
    TarotUseMin = 1.0, 0.0, 10.0, "use a tarot whose value is above this";
    SpectralUseMin = 3.0, 0.0, 15.0, "take a spectral whose value is above this";
    SuitTarot = 1.0, 0.0, 1.0, "use the suit tarots (Star, Moon, Sun, World) to convert off-suit cards into the deck's main suit (0 = never: Flush-main runs win 16% against 32% for Pair)";
    DeckThinMin = 40.0, 20.0, 60.0, "never thin the deck below this many cards";
    // ---- bosses ----------------------------------------------------------------------
    LeafSellGain = 1.15, 1.0, 3.0, "sell a joker for The Verdant Leaf if the best play improves by this factor";
    // ---- loop guards -------------------------------------------------------------------
    ShopActionCap = 24.0, 6.0, 60.0, "max shop-phase actions per visit before leaving";
}

/// The live parameter vector.
#[derive(Clone, Debug)]
pub struct Params {
    v: Vec<f32>,
}

impl Default for Params {
    fn default() -> Self {
        Params { v: SPECS.iter().map(|s| s.default).collect() }
    }
}

impl Params {
    #[inline]
    pub fn get(&self, p: P) -> f32 {
        self.v[p as usize]
    }
    #[inline]
    pub fn f(&self, p: P) -> f64 {
        self.v[p as usize] as f64
    }
    pub fn len(&self) -> usize {
        self.v.len()
    }
    pub fn is_empty(&self) -> bool {
        self.v.is_empty()
    }
    pub fn as_slice(&self) -> &[f32] {
        &self.v
    }
    pub fn set(&mut self, p: P, x: f32) {
        self.v[p as usize] = x;
    }
    /// Load a full vector (length must equal [`SPECS`]); values are clamped to
    /// their range.
    pub fn from_slice(x: &[f32]) -> Result<Params, String> {
        if x.len() != SPECS.len() {
            return Err(format!("expected {} parameters, got {}", SPECS.len(), x.len()));
        }
        Ok(Params {
            v: x.iter().zip(SPECS).map(|(&v, s)| v.clamp(s.lo, s.hi)).collect(),
        })
    }
    /// Parse `Name = value` lines (`#` comments); unknown names are an error,
    /// unlisted names keep their default.
    pub fn from_text(t: &str) -> Result<Params, String> {
        let mut p = Params::default();
        for (ln, line) in t.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (k, val) = line
                .split_once('=')
                .ok_or_else(|| format!("line {}: expected Name = value", ln + 1))?;
            let (k, val) = (k.trim(), val.trim());
            let idx = SPECS
                .iter()
                .position(|s| s.name == k)
                .ok_or_else(|| format!("line {}: unknown parameter {k}", ln + 1))?;
            let x: f32 = val.parse().map_err(|_| format!("line {}: bad number {val}", ln + 1))?;
            p.v[idx] = x.clamp(SPECS[idx].lo, SPECS[idx].hi);
        }
        Ok(p)
    }
    /// Dump in the `from_text` format.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        for (sp, v) in SPECS.iter().zip(&self.v) {
            s.push_str(&format!("{} = {}  # {}\n", sp.name, v, sp.doc));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_in_range_and_few() {
        assert!(SPECS.len() < 150);
        for s in SPECS {
            assert!(s.lo <= s.default && s.default <= s.hi, "{} default out of range", s.name);
        }
    }

    #[test]
    fn text_round_trip() {
        let mut p = Params::default();
        p.set(P::DollarPerLn, 55.0);
        let q = Params::from_text(&p.to_text()).unwrap();
        assert_eq!(q.get(P::DollarPerLn), 55.0);
        assert!(Params::from_text("Nope = 1").is_err());
        assert_eq!(Params::from_slice(p.as_slice()).unwrap().as_slice(), p.as_slice());
    }
}
