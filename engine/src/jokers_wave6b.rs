//! Joker wave 6b: the integration pass — jokers unlocked by the shop /
//! consumable / blind-flow contexts (BuyingCard, SellingSelf/Card,
//! RerollShop, UsingConsumable, OpenBooster, SkippingBooster,
//! PlayingCardAdded, SettingBlind, FirstHandDrawn), the mutable-scoring-card
//! machinery (Hiker/Vampire/Midas Mask), consumable creation from scoring
//! (`JokerEffect::create_consumable`), and the eval-flag jokers
//! (Splash/Pareidolia/Smeared/Four Fingers/Shortcut/Oops — registration
//! here, behavior in game.rs/scoring.rs via `JokerGlobals`/`EvalContext`).
//!
//! Wave protocol: this file owns its `Kind` enum, key mapping, ability init,
//! and `calculate` dispatch; the framework delegates via `JokerKind::W6B`.
//!
//! Special cases resolved OUTSIDE `calculate` (both blueprint-guarded, so
//! the copy machinery never reaches them):
//! - `vampire_before` / `midas_before`: called directly by scoring.rs's
//!   before-hook loop — they mutate the played cards, which the shared
//!   `JokerContext` cannot express.
//!
//! Deferred (not in `from_key`; the known-gaps manifest tracks them):
//! j_chicot / j_luchador (boss-disable timing), j_invisible (duplication),
//! j_perkeo (consumable copy at ending_shop), j_todo_list ('to_do' hand
//! pick not modeled in item_gen), j_hanging_chad / j_seltzer (wave 4),
//! j_hit_the_road / j_drivers_license / j_loyalty_card (fixture budget),
//! j_ceremonial (fixture budget; effect field exists), j_astronomer /
//! j_chaos / j_ring_master / j_juggler / j_drunkard / j_merry_andy /
//! j_troubadour / j_stuntman / j_credit_card-class add_to_deck jokers are
//! registered HERE with no calculate branches — their effects live in
//! `Game::joker_added_to_deck_effects`.

use crate::card::{Card, Enhancement};
use crate::hand_eval::{HandType, HAND_TYPES};
use crate::jokers::{
    CardArea, CreateConsumable, Joker, JokerContext, JokerEffect, JokerGlobals,
};
use crate::rng::BalatroRng;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    // --- scoring-context ---
    Hiker,
    LuckyCat,
    CardSharp,
    Obelisk,
    Vampire,
    MidasMask,
    Dna,
    Seance,
    Superposition,
    Vagabond,
    EightBall,
    SixthSense,
    IceCream,
    Runner,
    SquareJoker,
    SpaceJoker,
    FortuneTeller,
    TradingCard,
    BurntJoker,
    // --- shop / consumable / blind-flow ---
    FlashCard,
    RedCard,
    Campfire,
    Constellation,
    Hologram,
    GlassJoker,
    Caino,
    Madness,
    MarbleJoker,
    Certificate,
    Cartomancer,
    Hallucination,
    Burglar,
    RiffRaff,
    TurtleBean,
    Swashbuckler,
    DietCola,
    // --- flag/registration-only (behavior in game.rs / scoring.rs) ---
    Oops,
    Splash,
    Pareidolia,
    Smeared,
    FourFingers,
    Shortcut,
    // --- add_to_deck-only (behavior in Game::joker_added_to_deck_effects) ---
    Juggler,
    Drunkard,
    MerryAndy,
    Troubadour,
    Stuntman,
    ChaosTheClown,
    Astronomer,
    Showman,
}

pub fn from_key(key: &str) -> Option<Kind> {
    Some(match key {
        "j_hiker" => Kind::Hiker,
        "j_lucky_cat" => Kind::LuckyCat,
        "j_card_sharp" => Kind::CardSharp,
        "j_obelisk" => Kind::Obelisk,
        "j_vampire" => Kind::Vampire,
        "j_midas_mask" => Kind::MidasMask,
        "j_dna" => Kind::Dna,
        "j_seance" => Kind::Seance,
        "j_superposition" => Kind::Superposition,
        "j_vagabond" => Kind::Vagabond,
        "j_8_ball" => Kind::EightBall,
        "j_sixth_sense" => Kind::SixthSense,
        "j_ice_cream" => Kind::IceCream,
        "j_runner" => Kind::Runner,
        "j_square" => Kind::SquareJoker,
        "j_space" => Kind::SpaceJoker,
        "j_fortune_teller" => Kind::FortuneTeller,
        "j_trading" => Kind::TradingCard,
        "j_burnt" => Kind::BurntJoker,
        "j_flash" => Kind::FlashCard,
        "j_red_card" => Kind::RedCard,
        "j_campfire" => Kind::Campfire,
        "j_constellation" => Kind::Constellation,
        "j_hologram" => Kind::Hologram,
        "j_glass" => Kind::GlassJoker,
        "j_caino" => Kind::Caino,
        "j_madness" => Kind::Madness,
        "j_marble" => Kind::MarbleJoker,
        "j_certificate" => Kind::Certificate,
        "j_cartomancer" => Kind::Cartomancer,
        "j_hallucination" => Kind::Hallucination,
        "j_burglar" => Kind::Burglar,
        "j_riff_raff" => Kind::RiffRaff,
        "j_turtle_bean" => Kind::TurtleBean,
        "j_swashbuckler" => Kind::Swashbuckler,
        "j_diet_cola" => Kind::DietCola,
        "j_oops" => Kind::Oops,
        "j_splash" => Kind::Splash,
        "j_pareidolia" => Kind::Pareidolia,
        "j_smeared" => Kind::Smeared,
        "j_four_fingers" => Kind::FourFingers,
        "j_shortcut" => Kind::Shortcut,
        "j_juggler" => Kind::Juggler,
        "j_drunkard" => Kind::Drunkard,
        "j_merry_andy" => Kind::MerryAndy,
        "j_troubadour" => Kind::Troubadour,
        "j_stuntman" => Kind::Stuntman,
        "j_chaos" => Kind::ChaosTheClown,
        "j_astronomer" => Kind::Astronomer,
        "j_ring_master" => Kind::Showman,
        _ => return None,
    })
}

pub fn key(k: Kind) -> &'static str {
    match k {
        Kind::Hiker => "j_hiker",
        Kind::LuckyCat => "j_lucky_cat",
        Kind::CardSharp => "j_card_sharp",
        Kind::Obelisk => "j_obelisk",
        Kind::Vampire => "j_vampire",
        Kind::MidasMask => "j_midas_mask",
        Kind::Dna => "j_dna",
        Kind::Seance => "j_seance",
        Kind::Superposition => "j_superposition",
        Kind::Vagabond => "j_vagabond",
        Kind::EightBall => "j_8_ball",
        Kind::SixthSense => "j_sixth_sense",
        Kind::IceCream => "j_ice_cream",
        Kind::Runner => "j_runner",
        Kind::SquareJoker => "j_square",
        Kind::SpaceJoker => "j_space",
        Kind::FortuneTeller => "j_fortune_teller",
        Kind::TradingCard => "j_trading",
        Kind::BurntJoker => "j_burnt",
        Kind::FlashCard => "j_flash",
        Kind::RedCard => "j_red_card",
        Kind::Campfire => "j_campfire",
        Kind::Constellation => "j_constellation",
        Kind::Hologram => "j_hologram",
        Kind::GlassJoker => "j_glass",
        Kind::Caino => "j_caino",
        Kind::Madness => "j_madness",
        Kind::MarbleJoker => "j_marble",
        Kind::Certificate => "j_certificate",
        Kind::Cartomancer => "j_cartomancer",
        Kind::Hallucination => "j_hallucination",
        Kind::Burglar => "j_burglar",
        Kind::RiffRaff => "j_riff_raff",
        Kind::TurtleBean => "j_turtle_bean",
        Kind::Swashbuckler => "j_swashbuckler",
        Kind::DietCola => "j_diet_cola",
        Kind::Oops => "j_oops",
        Kind::Splash => "j_splash",
        Kind::Pareidolia => "j_pareidolia",
        Kind::Smeared => "j_smeared",
        Kind::FourFingers => "j_four_fingers",
        Kind::Shortcut => "j_shortcut",
        Kind::Juggler => "j_juggler",
        Kind::Drunkard => "j_drunkard",
        Kind::MerryAndy => "j_merry_andy",
        Kind::Troubadour => "j_troubadour",
        Kind::Stuntman => "j_stuntman",
        Kind::ChaosTheClown => "j_chaos",
        Kind::Astronomer => "j_astronomer",
        Kind::Showman => "j_ring_master",
    }
}

/// Ability-state init (mirror `Card:set_ability`; configs from the game.lua
/// prototypes via content.rs config_json, cited per kind).
pub fn init(j: &mut Joker, k: Kind) {
    match k {
        // j_ice_cream {extra = {chips = 100, chip_mod = 5}} — the melting
        // counter lives in the generic `chips` slot.
        Kind::IceCream => j.chips = 100.0,
        // j_runner / j_square {extra = {chips = 0, chip_mod = ...}}.
        Kind::Runner | Kind::SquareJoker => j.chips = 0.0,
        // j_flash {mult = 0, extra = 2} / j_red_card {extra = 3}: scaling
        // mult starts 0 (set_ability default).
        // j_swashbuckler {mult = 1}: set_ability copies config.mult, but
        // Card:update immediately overwrites it with the sum of the OTHER
        // jokers' sell costs (card.lua:4240-4247) — game.rs mirrors that
        // before every read; 0 is the empty-board value.
        Kind::Swashbuckler => j.mult = 0.0,
        // j_turtle_bean {extra = {h_size = 5, h_mod = 1}} — the remaining
        // hand-size bonus lives in the scalar `extra` slot.
        Kind::TurtleBean => j.extra = 5.0,
        // Static scalar `extra` configs (never mutated; carried so joker
        // state dumps match the oracle's ability.extra — values from the
        // game.lua prototypes via content.rs config_json).
        Kind::Hiker => j.extra = 5.0,
        Kind::LuckyCat => j.extra = 0.25,
        Kind::Obelisk => j.extra = 0.2,
        Kind::Vampire => j.extra = 0.1,
        Kind::Vagabond => j.extra = 4.0,
        Kind::EightBall => j.extra = 4.0,
        Kind::SpaceJoker => j.extra = 4.0,
        Kind::FortuneTeller => j.extra = 1.0,
        Kind::TradingCard => j.extra = 3.0,
        Kind::BurntJoker => j.extra = 4.0,
        Kind::FlashCard => j.extra = 2.0,
        Kind::RedCard => j.extra = 3.0,
        Kind::Campfire => j.extra = 0.25,
        Kind::Constellation => j.extra = 0.1,
        Kind::Hologram => j.extra = 0.25,
        Kind::GlassJoker => j.extra = 0.75,
        Kind::Caino => j.extra = 1.0,
        Kind::Madness => j.extra = 0.5,
        Kind::MarbleJoker => j.extra = 1.0,
        Kind::Cartomancer => {}
        Kind::Hallucination => j.extra = 2.0,
        Kind::Burglar => j.extra = 3.0,
        Kind::RiffRaff => j.extra = 2.0,
        // Scaling x_mult jokers start at 1 (set_ability Xmult default) —
        // already the shared default. Caino's caino_xmult starts 1 too
        // (card.lua:330) and lives in `x_mult` (no shared code reads it:
        // its joker_main arm below mirrors the generic branch).
        _ => {}
    }
}

/// `Card:get_id` (card.lua:957-962) — wave-local copy (framework helper is
/// private).
fn get_id(c: &Card) -> i32 {
    if c.is_stone() && !c.vampired {
        -1
    } else {
        c.id
    }
}

/// `Card:is_face()` (card.lua:964-970) with the Pareidolia global.
fn is_face(c: &Card, pareidolia: bool) -> bool {
    if c.debuff {
        return false;
    }
    matches!(get_id(c), 11..=13) || pareidolia
}

/// Vampire's `context.before` branch (card.lua:3465-3489), called directly
/// by scoring.rs (mutates the played cards — blueprint-guarded, debuff
/// checked by the caller). Strips the enhancement from every enhanced,
/// non-debuffed, non-vampired SCORING card (sets `vampired` — cleared by
/// the caller after the play resolves) and gains x0.1 per card eaten.
pub fn vampire_before(j: &mut Joker, play: &mut [Card], scoring: &[usize]) -> Option<JokerEffect> {
    let mut enhanced = 0usize;
    for &i in scoring {
        let c = &mut play[i];
        if c.enhancement != Enhancement::None && !c.debuff && !c.vampired {
            enhanced += 1;
            c.vampired = true;
            // set_ability(c_base) replaces the enhancement, keeps
            // edition/seal/perma_bonus (card.lua:292-313).
            c.enhancement = Enhancement::None;
            // ... and REBUILDS `ability` (card.lua:276-298): only
            // forced_selection and perma_bonus survive, so The Pillar's
            // `played_this_ante` mark is gone.
            if crate::FIX_PLAYED_MARK {
                if c.played_this_ante {
                    crate::fix_trace("FIX:set_ability_played_mark");
                }
                c.played_this_ante = false;
            }
        }
    }
    if enhanced > 0 {
        j.x_mult += 0.1 * enhanced as f64; // j_vampire extra = 0.1
        return Some(JokerEffect::default());
    }
    None
}

/// Midas Mask's `context.before` branch (card.lua:3443-3464), called
/// directly by scoring.rs: every face SCORING card becomes a Gold Card
/// (set_ability(m_gold) keeps edition/seal/perma_bonus).
pub fn midas_before(
    play: &mut [Card],
    scoring: &[usize],
    pareidolia: bool,
) -> Option<JokerEffect> {
    let mut faces = 0usize;
    for &i in scoring {
        if is_face(&play[i], pareidolia) {
            faces += 1;
            play[i].enhancement = Enhancement::Gold;
            // set_ability rebuilds `ability`: `played_this_ante` is gone.
            if crate::FIX_PLAYED_MARK {
                if play[i].played_this_ante {
                    crate::fix_trace("FIX:set_ability_played_mark");
                }
                play[i].played_this_ante = false;
            }
        }
    }
    (faces > 0).then(JokerEffect::default)
}

/// Consumable-creator slot gate: `#G.consumeables.cards +
/// G.GAME.consumeable_buffer < G.consumeables.config.card_limit`.
fn slots_free(g: &JokerGlobals) -> bool {
    g.consumable_count + (g.consumable_pending as usize) < g.consumable_slots
}

/// `Card:calculate_joker` branches for wave-6b jokers. `None` where the Lua
/// returns nil / falls through. Debuff is already checked by the framework.
pub fn calculate(
    j: &mut Joker,
    k: Kind,
    ctx: &JokerContext,
    g: &JokerGlobals,
    rng: &mut BalatroRng,
) -> Option<JokerEffect> {
    match ctx {
        // ------------------------------------------------ scoring contexts
        JokerContext::Before { hand } => match k {
            // card.lua:3427-3434 — Square Joker: played hand has exactly 4
            // cards → +extra.chip_mod (4) chips; message-only.
            Kind::SquareJoker if hand.full_hand.len() == 4 => {
                j.chips += 4.0;
                Some(JokerEffect::default())
            }
            // card.lua:3435-3442 — Runner: hand CONTAINS a Straight →
            // +extra.chip_mod (15) chips.
            Kind::Runner if hand.results.contains(HandType::Straight) => {
                j.chips += 15.0;
                Some(JokerEffect::default())
            }
            // card.lua:3420-3426 — Space Joker: 1-in-extra (4) shot at
            // leveling the played hand ('space' stream). Not
            // blueprint-guarded: copies roll and level too.
            Kind::SpaceJoker => {
                if rng.random("space") < g.prob_normal / 4.0 {
                    Some(JokerEffect {
                        level_up: true,
                        ..Default::default()
                    })
                } else {
                    None
                }
            }
            // card.lua:3452-3464 — DNA: first hand of the round, exactly
            // one played card → copy it into the hand (the scoring loop
            // materializes the copy + fires playing_card_added).
            Kind::Dna if g.hands_played_this_round == 0 && hand.full_hand.len() == 1 => {
                Some(JokerEffect {
                    copy_first_played: true,
                    ..Default::default()
                })
            }
            // card.lua:3543-3562 — Obelisk: x_mult grows extra (0.2) per
            // consecutive play of a NON-most-played hand; resets to 1 when
            // the scoring hand ties-or-beats every other visible hand.
            // `played` counts include the current play (incremented at
            // state_events.lua:574 before the hooks).
            Kind::Obelisk => {
                let play_more_than = g.scoring_hand_played;
                let mut reset = true;
                for (i, &h) in HAND_TYPES.iter().enumerate() {
                    if h != hand.text && g.hand_played_counts[i] >= play_more_than && g.hand_visible[i]
                    {
                        reset = false;
                    }
                }
                if reset {
                    if j.x_mult > 1.0 {
                        j.x_mult = 1.0;
                        return Some(JokerEffect::default());
                    }
                    None
                } else {
                    j.x_mult += 0.2;
                    None // Lua falls through (message shown via update)
                }
            }
            _ => None,
        },
        JokerContext::Individual {
            area: CardArea::Play,
            other_card,
            ..
        } => {
            let other: &Card = other_card;
            match k {
                // card.lua:3067-3075 — Hiker: every scored card gains
                // extra (5) permanent chips. NOT blueprint-guarded.
                Kind::Hiker => Some(JokerEffect {
                    perma_bonus_add: 5.0,
                    ..Default::default()
                }),
                // card.lua:3076-3082 — Lucky Cat: a Lucky card that
                // triggered (either roll) this rep grows x_mult by 0.25.
                Kind::LuckyCat if other.lucky_trigger => {
                    j.x_mult += 0.25;
                    Some(JokerEffect::default())
                }
                // card.lua:3106-3126 — 8 Ball: scored 8 has a 1-in-4 shot
                // ('8ball' stream) at creating a Tarot; the slot gate is
                // checked BEFORE the id/roll (Lua `and` order).
                Kind::EightBall if slots_free(g) => {
                    if get_id(other) == 8 && rng.random("8ball") < g.prob_normal / 4.0 {
                        Some(JokerEffect {
                            create_consumable: Some(CreateConsumable {
                                ctype: "Tarot",
                                append: "8ba",
                            }),
                            ..Default::default()
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        // card.lua:3631-4058 — joker_main.
        JokerContext::JokerMain { hand } => {
            match k {
                // Generic x_mult branch (card.lua:3653-3659) — scaling
                // xmult jokers with type '' (Lucky Cat, Campfire,
                // Constellation, Hologram, Glass, Madness, Obelisk,
                // Vampire) plus Caino's own arm at :4052 (identical shape).
                Kind::LuckyCat
                | Kind::Campfire
                | Kind::Constellation
                | Kind::Hologram
                | Kind::GlassJoker
                | Kind::Madness
                | Kind::Obelisk
                | Kind::Vampire
                | Kind::Caino
                    if j.x_mult > 1.0 =>
                {
                    Some(JokerEffect {
                        x_mult_mod: j.x_mult,
                        ..Default::default()
                    })
                }
                // card.lua:3743-3761 — Vagabond: create a Tarot when
                // dollars <= extra (4); slot-gated.
                Kind::Vagabond if slots_free(g) && g.dollars <= 4.0 => Some(JokerEffect {
                    create_consumable: Some(CreateConsumable {
                        ctype: "Tarot",
                        append: "vag",
                    }),
                    ..Default::default()
                }),
                // card.lua:3762-3786 — Superposition: an Ace in the scoring
                // hand AND the hand contains a Straight → Tarot.
                Kind::Superposition if slots_free(g) => {
                    let aces = hand
                        .scoring
                        .iter()
                        .filter(|&&i| get_id(&hand.full_hand[i]) == 14)
                        .count();
                    if aces >= 1 && hand.results.contains(HandType::Straight) {
                        Some(JokerEffect {
                            create_consumable: Some(CreateConsumable {
                                ctype: "Tarot",
                                append: "sup",
                            }),
                            ..Default::default()
                        })
                    } else {
                        None
                    }
                }
                // card.lua:3787-3811 — Seance: hand contains extra
                // .poker_hand (Straight Flush) → Spectral.
                Kind::Seance if slots_free(g) && hand.results.contains(HandType::StraightFlush) => {
                    Some(JokerEffect {
                        create_consumable: Some(CreateConsumable {
                            ctype: "Spectral",
                            append: "sea",
                        }),
                        ..Default::default()
                    })
                }
                // card.lua:3915-3921 — Ice Cream: +extra.chips (melting
                // counter) chips, unconditional.
                Kind::IceCream => Some(JokerEffect {
                    chip_mod: j.chips,
                    ..Default::default()
                }),
                // card.lua:3713-3718 — Stuntman: +extra.chip_mod (250) chips,
                // unconditional (its -2 hand size lives in add_to_deck).
                Kind::Stuntman => {
                    // DIAGNOSTIC (golden-digest attribution only)
                    #[cfg(feature = "pick_trace")]
                    crate::pick_trace::note("STUNTMAN_CHIPS", true, &[]);
                    Some(JokerEffect {
                        chip_mod: 250.0,
                        ..Default::default()
                    })
                }
                // card.lua:3901-3914 — Square Joker / Runner: +accumulated
                // extra.chips, unconditional (0 is a numeric no-op).
                Kind::SquareJoker | Kind::Runner => Some(JokerEffect {
                    chip_mod: j.chips,
                    ..Default::default()
                }),
                // card.lua:4016-4021 — Fortune Teller: +1 mult per Tarot
                // used this run, when > 0.
                Kind::FortuneTeller if g.tarot_used_total > 0 => Some(JokerEffect {
                    mult_mod: g.tarot_used_total as f64,
                    ..Default::default()
                }),
                // card.lua:3998-4003 (Flash) / :4034-4039 (Red Card) /
                // :3974-3979 (Swashbuckler): +accumulated mult when > 0.
                Kind::FlashCard | Kind::RedCard | Kind::Swashbuckler if j.mult > 0.0 => {
                    Some(JokerEffect {
                        mult_mod: j.mult,
                        ..Default::default()
                    })
                }
                // card.lua:4040-4045 — Card Sharp: the scoring hand type
                // was already played this round (played_this_round > 1;
                // the current play is included).
                Kind::CardSharp if g.scoring_played_this_round > 1 => Some(JokerEffect {
                    x_mult_mod: 3.0, // extra.Xmult
                    ..Default::default()
                }),
                _ => None,
            }
        }
        // card.lua:2603-2621 — Sixth Sense: a single played 6 on the
        // round's first hand is destroyed; a Spectral is created when a
        // consumable slot is free. Any Some(_) destroys at the call site.
        JokerContext::DestroyingCard { card, full_hand } => match k {
            Kind::SixthSense
                if full_hand.len() == 1
                    && get_id(card) == 6
                    && g.hands_played_this_round == 0 =>
            {
                Some(JokerEffect {
                    create_consumable: slots_free(g).then_some(CreateConsumable {
                        ctype: "Spectral",
                        append: "sixth",
                    }),
                    ..Default::default()
                })
            }
            _ => None,
        },
        // card.lua:3571-3600 — Ice Cream melts after every played hand.
        JokerContext::After { .. } => match k {
            Kind::IceCream => {
                if j.chips - 5.0 <= 0.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    j.chips -= 5.0; // extra.chip_mod
                    Some(JokerEffect::default())
                }
            }
            _ => None,
        },
        // card.lua:2749-2756 — Burnt Joker: the round's FIRST discard
        // levels the discarded selection's hand (not on The Hook's forced
        // discards). NOT blueprint-guarded. The caller levels the hand.
        JokerContext::PreDiscard { hook, .. } => match k {
            Kind::BurntJoker if g.discards_used == 0 && !hook => Some(JokerEffect {
                level_up: true,
                ..Default::default()
            }),
            _ => None,
        },
        // card.lua:2802-2813 — Trading Card: first discard of the round,
        // exactly one discarded card → destroy it and gain $3.
        JokerContext::Discard { full_hand, .. } => match k {
            Kind::TradingCard if g.discards_used == 0 && full_hand.len() == 1 => {
                Some(JokerEffect {
                    dollars: 3.0, // j_trading extra = 3
                    remove_card: true,
                    ..Default::default()
                })
            }
            _ => None,
        },
        // card.lua:2672-2707 — destroyed playing cards.
        JokerContext::RemovePlayingCards { removed } => match k {
            // Caino: +extra (1) caino_xmult per destroyed face card.
            Kind::Caino => {
                let faces = removed.iter().filter(|c| is_face(c, g.pareidolia)).count();
                if faces > 0 {
                    j.x_mult += faces as f64; // extra = 1
                    Some(JokerEffect::default())
                } else {
                    None
                }
            }
            // Glass Joker: +extra (0.75) x_mult per shattered Glass Card.
            Kind::GlassJoker => {
                let glass = removed
                    .iter()
                    .filter(|c| c.enhancement == Enhancement::Glass)
                    .count();
                if glass > 0 {
                    j.x_mult += 0.75 * glass as f64;
                    Some(JokerEffect::default())
                } else {
                    None
                }
            }
            _ => None,
        },
        // card.lua:2708-2735 — a consumable was used.
        JokerContext::UsingConsumable {
            key: ckey,
            set,
            hanged_glass,
        } => match k {
            // Glass Joker: Hanged Man destroying Glass Cards counts.
            Kind::GlassJoker if *ckey == "c_hanged_man" && *hanged_glass > 0 => {
                j.x_mult += 0.75 * *hanged_glass as f64;
                Some(JokerEffect::default())
            }
            // Fortune Teller: message only on Tarot use (state lives in
            // consumeable_usage_total).
            Kind::FortuneTeller if *set == "Tarot" => Some(JokerEffect::default()),
            // Constellation: +extra (0.1) x_mult per Planet used.
            Kind::Constellation if *set == "Planet" => {
                j.x_mult += 0.1;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:2395-2401 — Campfire: +extra (0.25) x_mult per card sold.
        JokerContext::SellingCard => match k {
            Kind::Campfire => {
                j.x_mult += 0.25;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:2361-2370 — Diet Cola: add a Double Tag when sold.
        JokerContext::SellingSelf => match k {
            Kind::DietCola => Some(JokerEffect {
                add_double_tag: true,
                ..Default::default()
            }),
            _ => None,
        },
        // card.lua:2403-2411 — Flash Card: +extra (2) mult per reroll.
        JokerContext::RerollShop => match k {
            Kind::FlashCard => {
                j.mult += 2.0;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:2441-2455 — Red Card: +extra (3) mult per skipped pack.
        JokerContext::SkippingBooster => match k {
            Kind::RedCard => {
                j.mult += 3.0;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:2335-2351 — Hallucination: 1-in-extra (2) shot at a
        // Tarot when any pack is opened ('halu'..ante stream; slot gate
        // BEFORE the roll).
        JokerContext::OpenBooster => match k {
            Kind::Hallucination if slots_free(g) => {
                if rng.random(&format!("halu{}", g.ante)) < g.prob_normal / 2.0 {
                    Some(JokerEffect {
                        create_consumable: Some(CreateConsumable {
                            ctype: "Tarot",
                            append: "hal",
                        }),
                        ..Default::default()
                    })
                } else {
                    None
                }
            }
            _ => None,
        },
        // card.lua:2456-2461 — Hologram: +extra (0.25) x_mult per playing
        // card added to the deck.
        JokerContext::PlayingCardAdded { count } => match k {
            Kind::Hologram if *count > 0 => {
                j.x_mult += *count as f64 * 0.25;
                Some(JokerEffect::default())
            }
            _ => None,
        },
        // card.lua:2491-2601 — blind selected.
        JokerContext::SettingBlind { boss } => match k {
            // Madness (:2503-2521): small/big blind only — +extra (0.5)
            // x_mult and destroy a random other joker ('madness' stream,
            // resolved by the caller).
            Kind::Madness if !boss => {
                j.x_mult += 0.5;
                Some(JokerEffect {
                    destroy_random_joker: true,
                    ..Default::default()
                })
            }
            // Burglar (:2522-2529): +extra (3) hands, discards to 0.
            Kind::Burglar => Some(JokerEffect {
                burglar: true,
                ..Default::default()
            }),
            // Riff-raff (:2530-2545): create min(2, free slots) common
            // jokers; gate checked here like the Lua.
            Kind::RiffRaff if (g.joker_count as i64) < g.joker_slots => Some(JokerEffect {
                riff_raff: true,
                ..Default::default()
            }),
            // Cartomancer (:2589-2601): create a Tarot if a slot is free.
            Kind::Cartomancer if slots_free(g) => Some(JokerEffect {
                create_consumable: Some(CreateConsumable {
                    ctype: "Tarot",
                    append: "car",
                }),
                ..Default::default()
            }),
            // Marble Joker (:2571-2588): add a Stone card to the deck.
            Kind::MarbleJoker => Some(JokerEffect {
                create_stone_card: true,
                ..Default::default()
            }),
            _ => None,
        },
        // card.lua:2462-2481 — first hand of the round drawn.
        JokerContext::FirstHandDrawn => match k {
            Kind::Certificate => Some(JokerEffect {
                create_cert_card: true,
                ..Default::default()
            }),
            _ => None,
        },
        // card.lua:2888-3010 — end of round.
        JokerContext::EndOfRound { boss_defeated, .. } => match k {
            // Campfire (:2889-2895): resets to x1 when a boss falls.
            Kind::Campfire if *boss_defeated && j.x_mult > 1.0 => {
                j.x_mult = 1.0;
                Some(JokerEffect::default())
            }
            // Turtle Bean (:2903-2942): hand-size bonus decays by
            // extra.h_mod (1) per round; eaten at 0.
            Kind::TurtleBean => {
                if j.extra - 1.0 <= 0.0 {
                    Some(JokerEffect {
                        self_destruct: true,
                        ..Default::default()
                    })
                } else {
                    j.extra -= 1.0;
                    Some(JokerEffect {
                        hand_size_delta: -1,
                        ..Default::default()
                    })
                }
            }
            _ => None,
        },
        _ => None,
    }
}
