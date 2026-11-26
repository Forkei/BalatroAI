//! Reason codes and loss digests.
//!
//! Every decision the expert returns carries the id of the rule that produced it
//! ([`Rule`]); the expert keeps the last few in a ring and, for every hand
//! decision, a compact snapshot of the situation. When a game is lost the host
//! asks for [`LossDigest`], so failures can be aggregated by rule, by ante and
//! by shortfall (`tools`: `expert_eval.py` prints the histograms).

macro_rules! rules {
    ($( $id:ident => $doc:expr ),* $(,)?) => {
        /// The rule that produced a decision (one id per rule function / branch).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum Rule { $( #[doc = $doc] $id ),* }
        impl Rule {
            pub const ALL: &'static [Rule] = &[ $( Rule::$id ),* ];
            pub fn name(self) -> &'static str {
                match self { $( Rule::$id => stringify!($id) ),* }
            }
            pub fn doc(self) -> &'static str {
                match self { $( Rule::$id => $doc ),* }
            }
        }
    };
}

rules! {
    // ---- blind select -----------------------------------------------------
    BlindPlay => "select the blind (no skip tag worth the payout and shop visit it costs)",
    BlindSkipTag => "skip the blind for its tag (tag value beats payout + shop visit and the board can beat the rest of the ante)",
    // ---- in round ---------------------------------------------------------
    PlaySureClear => "play the play that certainly clears the blind (exact preview, no luck / face-down involved)",
    PlayTactician => "play chosen by the engine tactician (expected clear probability over sampled worlds)",
    DiscardTactician => "discard chosen by the engine tactician (expected best-play improvement over redraws from the public deck)",
    PlayBestPreview => "play with the highest exact preview score (no search)",
    PlayLastHandBest => "last hand and nothing clears: play the highest score",
    PlaySlotCapFallback => "tactician named a slot the env cannot encode: best 8-slot play instead",
    BossLeafSell => "The Verdant Leaf: sell the cheapest joker to lift the blanket debuff because the board cannot clear with it",
    UseConsumableRound => "use a consumable on the hand at the start of the round",
    // ---- cash out / pack --------------------------------------------------
    CashOut => "cash out",
    PackPickJoker => "booster: take the joker that most improves the board",
    PackPickPlanet => "booster: take the planet for the hand type the build plays",
    PackPickTarot => "booster: take a tarot with a useful, well-targeted effect",
    PackPickSpectral => "booster: take a spectral with a clearly positive effect",
    PackPickPlayingCard => "booster: take a playing card that improves the deck",
    PackSkip => "booster: nothing worth taking",
    // ---- shop -------------------------------------------------------------
    ShopUsePlanet => "use a planet now (levels the hand type)",
    ShopUseConsumable => "use an untargeted consumable (money / joker / consumable creation)",
    ShopBuyJoker => "buy the joker with the best surplus over its price",
    ShopBuyJokerSwap => "sell the weakest joker to make room for a clearly better one",
    ShopSellWeak => "sell a joker that no longer earns its slot",
    ShopBuyVoucher => "buy the voucher",
    ShopBuyPlanet => "buy a planet for a hand type the build plays",
    ShopBuyConsumable => "buy a tarot / spectral that the build can use",
    ShopOpenPack => "open a booster pack",
    ShopReroll => "reroll the shop (spare money above the interest reserve, weak offers)",
    ShopLeave => "leave the shop",
    ShopSellConsumable => "sell a consumable that has no use",
    ShopMoveJoker => "re-seat jokers",
    // ---- fallback ---------------------------------------------------------
    FallbackLegal => "the proposed action was not legal; the first legal action was used instead",
    NotAnswered => "this decision kind is not answered by the expert (host plays it)",
}

/// One recorded decision: the rule and a short free-form note.
#[derive(Clone, Debug)]
pub struct Note {
    pub rule: Rule,
    pub ante: i32,
    pub detail: String,
}

/// Compact digest of a lost game.
#[derive(Clone, Debug, Default)]
pub struct LossDigest {
    pub ante: i32,
    pub round: i32,
    /// "bl_small" / "bl_big" / boss key of the blind being played.
    pub blind: String,
    pub req: f64,
    /// Score on the board before the last hand decision.
    pub round_chips: f64,
    pub best_preview: f64,
    /// (req - round_chips - best_preview) / req: > 0 means even the best last
    /// play would have fallen short by this fraction of the requirement.
    pub shortfall: f64,
    pub hands_left: u32,
    pub discards_left: u32,
    pub dollars: f64,
    pub jokers: Vec<String>,
    pub n_consumables: usize,
    /// Typical-play score of the board / requirement of the blind (build adequacy).
    pub adequacy: f64,
    pub last_rules: Vec<(Rule, String)>,
}

impl LossDigest {
    pub fn to_line(&self) -> String {
        format!(
            "ante={} round={} blind={} req={:.0} chips={:.0} best={:.0} shortfall={:.2} hands={} disc={} \
             $={:.0} adeq={:.2} jokers=[{}] rules=[{}]",
            self.ante,
            self.round,
            self.blind,
            self.req,
            self.round_chips,
            self.best_preview,
            self.shortfall,
            self.hands_left,
            self.discards_left,
            self.dollars,
            self.adequacy,
            self.jokers.join(","),
            self.last_rules
                .iter()
                .map(|(r, d)| if d.is_empty() { r.name().to_string() } else { format!("{}({})", r.name(), d) })
                .collect::<Vec<_>>()
                .join(">")
        )
    }
}
