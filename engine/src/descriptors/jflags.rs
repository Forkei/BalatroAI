//! Flag layer (secondary): what the probes cannot see, hand-reviewed from
//! `vendor/balatro_src/card.lua` (each flag cites its Lua lines), plus the
//! prototype fields straight from `content.rs` (game.lua:368-526).
//!
//! [`REVIEWED`] additionally lists, per PROBE column, the jokers a human
//! reading card.lua says must light it. It is not exported as columns (the
//! probe is the source); the test-suite checks probe == review for each entry
//! (D10 step 3: "agreement must be 100% except <=5 documented exceptions").

use super::{enc, Rec};
use crate::content;

/// One hand-reviewed boolean flag.
pub struct Flag {
    pub name: &'static str,
    /// Lua reference (file:line of the branch the flag was read from).
    pub lua: &'static str,
    pub keys: &'static [&'static str],
}

pub const FLAGS: &[Flag] = &[
    // ---- creators: WHAT they create (probes only count items)
    Flag {
        name: "f_creates_tarot",
        lua: "card.lua:3106 (8 Ball) :2336 (Hallucination) :2545 (Cartomancer) :3743 (Vagabond) :3762 (Superposition)",
        keys: &["j_8_ball", "j_hallucination", "j_cartomancer", "j_vagabond", "j_superposition"],
    },
    Flag {
        name: "f_creates_spectral",
        lua: "card.lua:3787 (Seance) :2604 (Sixth Sense)",
        keys: &["j_seance", "j_sixth_sense"],
    },
    Flag {
        name: "f_creates_joker",
        lua: "card.lua:2529 (Riff-raff: 2 commons at blind start) :2371 (Invisible Joker: copy of a random joker when sold after 2 rounds)",
        keys: &["j_riff_raff", "j_invisible"],
    },
    Flag {
        name: "f_creates_playing_card",
        lua: "card.lua:3501 (DNA) :2580 (Marble Joker: Stone card) :2463 (Certificate: sealed card)",
        keys: &["j_dna", "j_marble", "j_certificate"],
    },
    Flag {
        name: "f_copies_consumable",
        lua: "card.lua:2413 (Perkeo: Negative copy of a random consumable when the shop closes)",
        keys: &["j_perkeo"],
    },
    Flag {
        name: "f_creates_tag",
        lua: "card.lua:2361 (Diet Cola: free Double Tag when sold)",
        keys: &["j_diet_cola"],
    },
    Flag {
        name: "f_needs_free_slot",
        lua: "card.lua:3106 :2336 :2545 :3743 :3762 :3787 :2604 (consumable_buffer < card_limit gate) :2529 (joker slots)",
        keys: &[
            "j_8_ball",
            "j_hallucination",
            "j_cartomancer",
            "j_vagabond",
            "j_superposition",
            "j_seance",
            "j_sixth_sense",
            "j_riff_raff",
        ],
    },
    // ---- destroyers
    Flag {
        name: "f_destroys_joker",
        lua: "card.lua:2503 (Madness: random other joker) :2561 (Ceremonial Dagger: the joker to its right)",
        keys: &["j_madness", "j_ceremonial"],
    },
    Flag {
        name: "f_destroys_card",
        lua: "card.lua:2604 (Sixth Sense destroys the played 6) :2802 (Trading Card destroys the first discard)",
        keys: &["j_sixth_sense", "j_trading"],
    },
    Flag {
        name: "f_scales_on_destruction",
        lua: "card.lua:2673 (Caino: +x per destroyed face card) :2687 :2709 (Glass Joker: +x per shattered Glass Card)",
        keys: &["j_caino", "j_glass"],
    },
    // ---- reads game state the probes vary
    Flag {
        name: "f_reads_dollars",
        lua: "card.lua:4037 (Bull: +2 chips per $) :4046 (Bootstraps: +2 mult per $5)",
        keys: &["j_bull", "j_bootstraps"],
    },
    // ---- copy / position
    Flag {
        name: "f_copier",
        lua: "card.lua:2304-2335 (Blueprint copies the joker to its right, Brainstorm the leftmost)",
        keys: &["j_blueprint", "j_brainstorm"],
    },
    Flag {
        name: "f_position_dependent",
        lua: "card.lua:2304 (Blueprint: right neighbour) :2321 (Brainstorm: leftmost) :2561 (Ceremonial Dagger: right neighbour)",
        keys: &["j_blueprint", "j_brainstorm", "j_ceremonial"],
    },
    // ---- blind / boss interaction
    Flag {
        name: "f_acts_on_boss_blind",
        lua: "card.lua:2492 (Chicot: boss only) :2355 (Luchador: disables the active boss) :3719 :2736 (Matador: when the boss ability triggers) :2896 (Rocket: payout grows when a boss is defeated)",
        keys: &["j_chicot", "j_luchador", "j_matador", "j_rocket"],
    },
    Flag {
        name: "f_acts_on_small_big_blind",
        lua: "card.lua:2503 (Madness: `not context.blind.boss`)",
        keys: &["j_madness"],
    },
    Flag {
        name: "f_first_hand_only",
        lua: "card.lua:3501 (DNA: hands_played == 0) :2604 (Sixth Sense: hands_played == 0) :2463 (Certificate: first hand drawn)",
        keys: &["j_dna", "j_sixth_sense", "j_certificate"],
    },
    Flag {
        name: "f_rotating_target",
        lua: "card.lua:3127 (The Idol) :3255 (Ancient Joker) :2814 (Castle) :2825 (Mail-In Rebate) :2975 :3491 (To Do List) - the target rank / suit / hand is re-rolled every round",
        keys: &["j_idol", "j_ancient", "j_castle", "j_mail", "j_todo_list"],
    },
    // ---- availability
    Flag {
        name: "f_gated_by_deck_enhancement",
        lua: "game.lua P_CENTERS enhancement_gate + common_events.lua:2012-2016 (only appears while the deck holds a Steel / Stone / Lucky / Gold / Glass card)",
        keys: &["j_steel_joker", "j_stone", "j_lucky_cat", "j_ticket", "j_glass"],
    },
    Flag {
        name: "f_gated_by_extinction",
        lua: "common_events.lua:2027-2028 no_pool_flag / yes_pool_flag (Gros Michel leaves the pool once extinct; Cavendish needs that)",
        keys: &["j_gros_michel", "j_cavendish"],
    },
];

/// Per probe column, the jokers a human reading card.lua says must light it.
/// `(column, lua reference, keys)`; "light" means a non-zero value.
pub const REVIEWED: &[(&str, &str, &[&str])] = &[
    ("rule_four_fingers", "misc_functions.lua:524/:550", &["j_four_fingers"]),
    ("rule_shortcut", "misc_functions.lua:567", &["j_shortcut"]),
    ("rule_smeared", "card.lua:4072/:4084", &["j_smeared"]),
    ("rule_splash", "state_events.lua:583", &["j_splash"]),
    ("rule_pareidolia", "card.lua:964-970", &["j_pareidolia"]),
    ("rule_showman", "common_events.lua:1987/:2090/:2096", &["j_ring_master"]),
    ("rule_planets_free", "card.lua:380", &["j_astronomer"]),
    ("a_hand_size", "card.lua:586-592/:605/:623/:627", &["j_juggler", "j_turtle_bean", "j_troubadour", "j_merry_andy", "j_stuntman"]),
    ("a_discards", "card.lua:589-592 (d_size)", &["j_drunkard", "j_merry_andy"]),
    ("a_hands", "card.lua:623 (h_plays = -1)", &["j_troubadour"]),
    ("a_interest", "card.lua:613", &["j_to_the_moon"]),
    ("a_bankrupt", "card.lua:593", &["j_credit_card"]),
    ("a_free_rerolls", "card.lua:601", &["j_chaos"]),
    ("a_prob_ln", "card.lua:608", &["j_oops"]),
    ("o_copies_right", "card.lua:2304", &["j_blueprint"]),
    ("o_copies_left", "card.lua:2321", &["j_brainstorm"]),
    ("r_count", "card.lua:3342-3395", &["j_hack", "j_sock_and_buskin", "j_dusk", "j_hanging_chad", "j_selzer", "j_mime"]),
    ("b_boss_disabled", "card.lua:2492", &["j_chicot"]),
    ("s_boss_disabled", "card.lua:2355", &["j_luchador"]),
    ("e_saves_from_loss", "card.lua:3047", &["j_mr_bones"]),
    ("x_expires_plays", "card.lua:3571 (Ice Cream) :3601 (Seltzer)", &["j_ice_cream", "j_selzer"]),
    ("x_expires_rounds", "card.lua:2903 (Turtle Bean) :2945 (Popcorn)", &["j_turtle_bean", "j_popcorn"]),
    ("x_eor_destroys_self", "card.lua:3019-3044 (Gros Michel / Cavendish extinction roll)", &["j_gros_michel", "j_cavendish"]),
    ("luck_gated", "card.lua:3106 :3175 :3247 :3302 :3420 :2336 :3019 (every `pseudorandom(...) < probabilities.normal/odds` gate reachable from a scoring or flow context)", &["j_8_ball", "j_business", "j_bloodstone", "j_reserved_parking", "j_space", "j_hallucination", "j_gros_michel", "j_cavendish"]),
    ("h_levels_up_hand", "card.lua:3420 (Space Joker) - luck-gated", &["j_space"]),
    ("d_hands_played_total", "card.lua:3632 (Loyalty Card: every 6th hand)", &["j_loyalty_card"]),
    ("k_rank_king", "card.lua:3287 (Baron) :3320 (Raised Fist: any held card) :3302 (Reserved Parking: held faces)", &["j_baron", "j_raised_fist", "j_reserved_parking"]),
    ("k_rank_queen", "card.lua:3272 (Shoot the Moon) :3320 (Raised Fist) :3302 (Reserved Parking)", &["j_shoot_the_moon", "j_raised_fist", "j_reserved_parking"]),
    ("c_first_face_only", "card.lua:3093-3105 (Photograph: first scoring face)", &["j_photograph"]),
    ("c_target_gated", "card.lua:3127 :3255", &["j_idol", "j_ancient"]),
    ("o_boosts_uncommon", "card.lua:3397 (Baseball Card)", &["j_baseball"]),
    ("r_held", "card.lua:3387 (Mime)", &["j_mime"]),
    ("r_final_hand", "card.lua:3360 (Dusk)", &["j_dusk"]),
    ("r_first_only", "card.lua:3352 (Hanging Chad)", &["j_hanging_chad"]),
    ("d_stone_cards", "card.lua:3922 (Stone Joker)", &["j_stone"]),
    ("d_steel_cards", "card.lua:3929 (Steel Joker)", &["j_steel_joker"]),
    ("d_tarots_used", "card.lua:4016 (Fortune Teller)", &["j_fortune_teller"]),
    ("d_skips", "card.lua:4176 (Throwback)", &["j_throwback"]),
    ("d_enhanced_cards", "card.lua:3943 :4179 (Driver's License)", &["j_drivers_license"]),
    ("d_held_black", "card.lua:3951 (Blackboard)", &["j_blackboard"]),
    ("d_deck_count", "card.lua:3887 (Blue Joker)", &["j_blue_joker"]),
    ("d_deck_below_52", "card.lua:3894 (Erosion)", &["j_erosion"]),
    ("d_joker_count", "card.lua:3678 (Abstract Joker) :4206 (Joker Stencil)", &["j_abstract", "j_stencil"]),
    ("d_other_sell_value", "card.lua:4240 (Swashbuckler)", &["j_swashbuckler"]),
    ("d_discards_left", "card.lua:3707 (Banner) :3694 (Mystic Summit)", &["j_banner", "j_mystic_summit"]),
    ("d_dollars", "card.lua:4037 (Bull) :4046 (Bootstraps)", &["j_bull", "j_bootstraps"]),
    ("d_hands_left", "card.lua:3688 (Acrobat)", &["j_acrobat"]),
    ("d_hand_played_this_round", "card.lua:4040 (Card Sharp)", &["j_card_sharp"]),
];

/// Hand-reviewed deviations of the ENGINE from the Lua that a probe exposed
/// (these jokers are inert / incomplete in the simulation); `(key, what)`.
/// They are NOT descriptor problems: they are simulation bugs, listed in
/// docs/DESCRIPTORS.md and the final report.
pub const ENGINE_DEVIATIONS: &[(&str, &str)] = &[];

/// Emit the flag-layer columns of one joker.
pub fn flags_joker(key: &str, r: &mut Rec) {
    let p = content::JOKERS.iter().find(|j| j.key == key).expect("joker key");
    // ---- prototype fields (game.lua:368-526)
    for (i, nm) in ["common", "uncommon", "rare", "legendary"].iter().enumerate() {
        r.flag("proto", format!("proto_rarity_{nm}"), p.rarity == i as i32 + 1);
    }
    r.put("proto", "proto_cost", enc(p.cost as f64, 20.0));
    r.flag("proto", "proto_blueprint_compat", p.blueprint_compat);
    r.flag("proto", "proto_eternal_compat", p.eternal_compat);
    r.flag("proto", "proto_perishable_compat", p.perishable_compat);
    r.flag("proto", "proto_locked", !p.unlocked);
    // ---- hand-reviewed flags
    for f in FLAGS {
        r.flag("flag", f.name, f.keys.contains(&key));
    }
}
