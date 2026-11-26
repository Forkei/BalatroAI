//! Skip tags (`vendor/balatro_src/tag.lua`) and the boss-reroll flow.
//!
//! All 24 tags are modeled. Where each context fires, with the game's own
//! event order folded into synchronous Rust (the event queue is FIFO and
//! every effect below is deterministic, so only the ORDER of effects and of
//! RNG draws matters):
//!
//! | tag.lua context     | fired from                                         | tags |
//! |---------------------|----------------------------------------------------|------|
//! | `tag_add`           | `add_tag` (UI_definitions.lua:1266)                | Double |
//! | `immediate`         | blind-select screen (game.lua:3290) / `skip_blind` | Skip, Garbage, Handy, Economy, Orbital, Top-up |
//! | `new_blind_choice`  | same, then after every pack / boss reroll          | Charm, Meteor, Ethereal, Standard, Buffoon, Boss |
//! | `round_start_bonus` | `new_round` (game.lua:3213)                        | Juggle |
//! | `eval`              | `evaluate_round` (state_events.lua:1183)           | Investment |
//! | `shop_start`        | `update_shop` (game.lua:3093)                      | D6 |
//! | `store_joker_create`| `create_card_for_shop` (UI_definitions.lua:754)    | Uncommon, Rare |
//! | `store_joker_modify`| `create_card_for_shop` + queued per ordinary card  | Foil, Holographic, Polychrome, Negative |
//! | `voucher_add`       | `update_shop` after the packs (game.lua:3161)      | Voucher |
//! | `shop_final_pass`   | `update_shop` last (game.lua:3164)                 | Coupon |
//!
//! Every `apply_to_run` loop skips tags with `triggered` set; the game
//! removes a triggered tag a moment later (`Tag:remove`), which here is the
//! `retain(!triggered)` that closes each pass.
//!
//! RNG: Top-up (`'top'` joker creates), Rare/Uncommon (`'rta'`/`'uta'`
//! creates), the Voucher Tag (`'Voucher_fromtag'` stream) and boss rerolls
//! (the `'boss'` stream through `get_new_boss`) draw; everything else is
//! deterministic. The booster tags pick their pack variant with the
//! UNSEEDED `math.random(1,2)` (Charm `p_arcana_mega_1|2`, Meteor
//! `p_celestial_mega_1|2`); the two variants share every config value
//! (game.lua:665-696), so `_1` is used and tests compare the normalized
//! pack name.

use super::*;
use crate::item_gen::Edition as GenEdition;

/// Every tag key the engine applies the effect of when a blind is skipped
/// (the full P_TAGS roster, game.lua:225-248, in prototype `order`).
pub const MODELED_TAGS: [&str; 24] = [
    "tag_uncommon",
    "tag_rare",
    "tag_negative",
    "tag_foil",
    "tag_holo",
    "tag_polychrome",
    "tag_investment",
    "tag_voucher",
    "tag_boss",
    "tag_standard",
    "tag_charm",
    "tag_meteor",
    "tag_buffoon",
    "tag_handy",
    "tag_garbage",
    "tag_ethereal",
    "tag_coupon",
    "tag_double",
    "tag_juggle",
    "tag_d_six",
    "tag_top_up",
    "tag_skip",
    "tag_orbital",
    "tag_economy",
];

/// Is `key` a tag whose effect the engine applies? (All 24.) The env's skip
/// mask follows this predicate.
pub fn tag_is_modeled(key: &str) -> bool {
    MODELED_TAGS.contains(&key)
}

/// DIAGNOSTIC (feature `legacy_tag_noops`): the 16 tags that used to be
/// silent no-ops stay no-ops, Observatory is off.
pub(super) const LEGACY_TAG_NOOPS: bool = cfg!(feature = "legacy_tag_noops");

/// The free pack a 'new_blind_choice' booster tag opens (tag.lua:208-262).
fn tag_pack_key(tag: &str) -> Option<&'static str> {
    match tag {
        "tag_charm" => Some("p_arcana_mega_1"),
        "tag_meteor" => Some("p_celestial_mega_1"),
        "tag_ethereal" => Some("p_spectral_normal_1"),
        "tag_standard" => Some("p_standard_mega_1"),
        "tag_buffoon" => Some("p_buffoon_mega_1"),
        _ => None,
    }
}

fn is_new_blind_choice(tag: &str) -> bool {
    tag == "tag_boss" || tag_pack_key(tag).is_some()
}

fn tag_edition(tag: &str) -> Option<GenEdition> {
    match tag {
        "tag_foil" => Some(GenEdition::Foil),
        "tag_holo" => Some(GenEdition::Holo),
        "tag_polychrome" => Some(GenEdition::Polychrome),
        "tag_negative" => Some(GenEdition::Negative),
        _ => None,
    }
}

/// DIAGNOSTIC (feature `pick_trace`): log that a formerly-unmodeled tag
/// effect fired (the golden-digest test prints it as a PICKTRACE line).
#[inline]
fn trace(kind: &'static str) {
    #[cfg(feature = "pick_trace")]
    crate::pick_trace::note(kind, true, &[]);
    #[cfg(not(feature = "pick_trace"))]
    let _ = kind;
}

impl Game {
    // -----------------------------------------------------------------
    // 'immediate' pass
    // -----------------------------------------------------------------

    /// The 'immediate' tag pass (button_callbacks.lua:2771-2775 /
    /// game.lua:3291-3292): Skip, Garbage, Handy, Economy, Orbital and
    /// Top-up, in `G.GAME.tags` order.
    pub(super) fn apply_immediate_tags(&mut self) {
        for i in 0..self.tags.len() {
            if self.tags[i].triggered {
                continue;
            }
            match self.tags[i].key.as_str() {
                "tag_skip" => {
                    // skip_bonus = 5 per skip this run (tag.lua:149-156).
                    self.dollars += self.skips as f64 * 5.0;
                }
                "tag_garbage" => {
                    // $1 per unused discard this run (tag.lua:158-165).
                    self.dollars += self.unused_discards as f64;
                }
                "tag_handy" => {
                    // $1 per hand played this run (tag.lua:167-174).
                    self.dollars += self.hands_played_total as f64;
                }
                "tag_economy" => {
                    // Double money, +$40 max (tag.lua:176-189):
                    // math.min(max, math.max(0, dollars)).
                    self.dollars += self.dollars.clamp(0.0, 40.0);
                }
                "tag_orbital" => {
                    // +3 levels on the drawn hand (tag.lua:191-204).
                    if let Some(h) = self.tags[i].orbital_hand {
                        self.levels.level_up(h, 3);
                    }
                }
                "tag_top_up" if !LEGACY_TAG_NOOPS => {
                    // tag.lua:131-146: up to spawn_jokers = 2 Common jokers
                    // ('top' stream, rarity arg 0 -> Common), each only while
                    // a joker slot is free (checked per iteration, so a
                    // Negative first joker lets the second one in).
                    trace("TAG:top_up");
                    for _ in 0..2 {
                        if (self.jokers.len() as i64) < self.joker_slots {
                            let args = CreateCardArgs {
                                rarity: Some(0.0),
                                key_append: "top",
                                ..Default::default()
                            };
                            let gc = create_card(
                                &mut self.rng,
                                &mut self.item_ctx,
                                "Joker",
                                Area::Other,
                                &args,
                            );
                            self.add_joker_from_gencard(&gc);
                        }
                    }
                }
                _ => continue,
            }
            self.tags[i].triggered = true;
        }
        self.tags.retain(|t| !t.triggered);
    }

    // -----------------------------------------------------------------
    // 'new_blind_choice' pass: free packs and the Boss Tag
    // -----------------------------------------------------------------

    /// `for i = 1, #G.GAME.tags do if apply_to_run({type='new_blind_choice'})
    /// then break end end` — fires the FIRST untriggered booster / Boss tag.
    /// A booster tag opens its pack and the pass resumes when the pack
    /// closes (`finish_pack`); a Boss Tag rerolls the boss and the pass
    /// resumes inside `reroll_boss_flow` (button_callbacks.lua:2845-2849).
    pub(super) fn apply_new_blind_choice_tags(&mut self) {
        if LEGACY_TAG_NOOPS {
            return;
        }
        let Some(i) = self
            .tags
            .iter()
            .position(|t| !t.triggered && is_new_blind_choice(&t.key))
        else {
            return;
        };
        self.tags[i].triggered = true;
        let key = self.tags[i].key.clone();
        self.tags.retain(|t| !t.triggered);
        trace(match key.as_str() {
            "tag_boss" => "TAG:boss",
            "tag_charm" => "TAG:charm",
            "tag_meteor" => "TAG:meteor",
            "tag_ethereal" => "TAG:ethereal",
            "tag_standard" => "TAG:standard",
            _ => "TAG:buffoon",
        });
        if key == "tag_boss" {
            // G.from_boss_tag = true; G.FUNCS.reroll_boss() — free.
            self.reroll_boss_flow(true);
        } else if let Some(pack) = tag_pack_key(&key) {
            // Card(..., G.P_CENTERS[pack]) with card.cost = 0, then
            // G.FUNCS.use_card (tag.lua:208-262): Card:open from BLIND_SELECT.
            self.open_pack(pack);
        }
    }

    // -----------------------------------------------------------------
    // Boss reroll (Boss Tag, Director's Cut, Retcon)
    // -----------------------------------------------------------------

    /// `G.FUNCS.reroll_boss_button` availability (button_callbacks.lua:
    /// 2784-2799): $10 above `bankrupt_at`, and Retcon (unlimited) or
    /// Director's Cut with no reroll yet this ante. The button lives on the
    /// blind-select screen.
    pub fn can_reroll_boss(&self) -> bool {
        self.state == State::BlindSelect
            && (self.dollars - self.bankrupt_at) - 10.0 >= 0.0
            && (self.item_ctx.used_vouchers.contains("v_retcon")
                || (self.item_ctx.used_vouchers.contains("v_directors_cut")
                    && !self.boss_rerolled))
    }

    /// Pay $10 and redraw the ante's boss (`G.FUNCS.reroll_boss`,
    /// button_callbacks.lua:2801-2850). Returns false (no change) when
    /// `can_reroll_boss` is false.
    pub fn reroll_boss(&mut self) -> bool {
        if !self.can_reroll_boss() {
            return false;
        }
        self.reroll_boss_flow(false);
        true
    }

    /// `reroll_boss`: `boss_rerolled = true`, -$10 unless it comes from the
    /// Boss Tag, `blind_choices.Boss = get_new_boss()`, then the
    /// 'new_blind_choice' pass resumes. `get_new_boss` draws the 'boss'
    /// stream (no re-roll counter in the key; the previous boss keeps its
    /// `bosses_used` count, so the least-used filter steers away from it).
    fn reroll_boss_flow(&mut self, from_tag: bool) {
        self.boss_rerolled = true;
        if !from_tag {
            self.dollars -= 10.0;
        }
        self.boss = match &self.force_boss {
            Some(key) => key.clone(),
            None => get_new_boss(&mut self.rng, &mut self.item_ctx).to_string(),
        };
        self.apply_new_blind_choice_tags();
    }

    // -----------------------------------------------------------------
    // Shop hooks
    // -----------------------------------------------------------------

    /// Build the shop for `cash_out` (`Game:update_shop`, game.lua:3085-3170):
    /// D6 ('shop_start'), the joker slots (Uncommon / Rare / edition tags),
    /// the ante voucher, the two packs, then the Voucher Tag ('voucher_add')
    /// and Coupon Tag ('shop_final_pass'). Playing cards created for the
    /// shop get their deck-counter id here (see `stamp_playing_card`).
    pub(super) fn open_shop(&mut self) -> ShopState {
        // shop_start: D6 Tag (once per shop, tag.lua:299-309).
        if !LEGACY_TAG_NOOPS {
            for i in 0..self.tags.len() {
                if !self.tags[i].triggered && self.tags[i].key == "tag_d_six" && !self.shop_d6ed {
                    self.shop_d6ed = true;
                    self.tags[i].triggered = true;
                    trace("TAG:d6");
                    // temp_reroll_cost = 0; calculate_reroll_cost(true).
                    self.temp_reroll_cost = Some(0.0);
                    self.calculate_reroll_cost(true);
                }
            }
        }
        let mut shop = ShopState::default();
        let n = self.item_ctx.shop_joker_max;
        shop.jokers = self.create_shop_cards(n);
        if !self.voucher.is_empty() {
            let key = self.voucher.clone();
            shop.voucher = Some(shop_voucher_card(&mut self.item_ctx, &key));
        }
        shop.boosters = shop_pack_cards(&mut self.rng, &mut self.item_ctx);
        if !LEGACY_TAG_NOOPS {
            // voucher_add: every Voucher Tag adds one voucher card to
            // G.shop_vouchers (key from the 'Voucher_fromtag' stream; the
            // pool excludes vouchers already sitting in the shop).
            for i in 0..self.tags.len() {
                if !self.tags[i].triggered && self.tags[i].key == "tag_voucher" {
                    self.tags[i].triggered = true;
                    trace("TAG:voucher");
                    let key = get_next_voucher_key(&mut self.rng, &self.item_ctx, true);
                    let card = shop_voucher_card(&mut self.item_ctx, key);
                    if shop.voucher.is_none() && shop.extra_vouchers.is_empty() {
                        shop.voucher = Some(card);
                    } else {
                        shop.extra_vouchers.push(card);
                    }
                }
            }
            // shop_final_pass: Coupon Tag (once per shop, tag.lua:392-410)
            // makes every current joker-row card and pack free.
            for i in 0..self.tags.len() {
                if !self.tags[i].triggered && self.tags[i].key == "tag_coupon" && !self.shop_free {
                    self.shop_free = true;
                    self.tags[i].triggered = true;
                    trace("TAG:coupon");
                    for c in shop.jokers.iter_mut().chain(shop.boosters.iter_mut()) {
                        c.couponed = true;
                        c.cost = 0;
                    }
                }
            }
        }
        self.tags.retain(|t| !t.triggered);
        // Card:set_cost runs at creation with the owned jokers in place: with an Astronomer every
        // Planet card and Celestial pack of the new shop costs 0 (card.lua:380), not only after a
        // purchase or a reroll re-priced the row.
        if !cfg!(feature = "legacy_astronomer_shop") && self.astronomer_owned() {
            for c in shop.jokers.iter_mut().chain(shop.boosters.iter_mut()) {
                let c_cost = self.shop_card_cost(c);
                if c_cost != c.cost {
                    crate::fix_trace("FIX:astronomer_shop");
                    c.cost = c_cost;
                }
            }
        }
        shop
    }

    /// `G.FUNCS.reroll_shop`'s card refill (button_callbacks.lua:2866-2885):
    /// the old joker row dissolves (highest slot first), then
    /// `create_card_for_shop` refills it with the tag hooks live.
    pub(super) fn reroll_shop_cards(&mut self, shop: &mut ShopState) {
        for card in shop.jokers.drain(..).rev() {
            card_removed(&mut self.item_ctx, &card.center_key);
        }
        let n = self.item_ctx.shop_joker_max;
        shop.jokers = self.create_shop_cards(n);
        self.tags.retain(|t| !t.triggered);
    }

    /// `n` consecutive `create_card_for_shop` calls
    /// (UI_definitions.lua:742-800) with the tag hooks.
    ///
    /// Per call: every untriggered 'store_joker_create' tag is offered the
    /// slot in tag order until one yields a card (Rare may "nope" and let
    /// the next tag try); that card is then offered to the
    /// 'store_joker_modify' tags SYNCHRONOUSLY. An ordinary card instead
    /// queues its modify pass as an EVENT, which runs after the whole fill
    /// (including later synchronous Rare/Uncommon cards) — so an edition tag
    /// can be consumed by a later Rare/Uncommon card before the earlier
    /// ordinary card's event sees it. This function mirrors that order.
    pub(super) fn create_shop_cards(&mut self, n: usize) -> Vec<GenCard> {
        let mut cards: Vec<GenCard> = Vec::with_capacity(n);
        let mut queued: Vec<usize> = Vec::new();
        for _ in 0..n {
            let mut forced: Option<GenCard> = None;
            if !LEGACY_TAG_NOOPS {
                for k in 0..self.tags.len() {
                    if forced.is_none() {
                        forced = self.tag_store_joker_create(k);
                    }
                }
            }
            match forced {
                Some(mut c) => {
                    self.tag_store_joker_modify(&mut c);
                    cards.push(c);
                }
                None => {
                    let mut c = create_card_for_shop(&mut self.rng, &mut self.item_ctx);
                    stamp_playing_card(&mut self.next_card_index, &mut c);
                    queued.push(cards.len());
                    cards.push(c);
                }
            }
        }
        for idx in queued {
            let mut c = std::mem::replace(&mut cards[idx], placeholder_card());
            self.tag_store_joker_modify(&mut c);
            cards[idx] = c;
        }
        cards
    }

    /// tag.lua 'store_joker_create' for tag `k`: Rare / Uncommon.
    fn tag_store_joker_create(&mut self, k: usize) -> Option<GenCard> {
        if self.tags[k].triggered {
            return None;
        }
        let (rarity, append) = match self.tags[k].key.as_str() {
            "tag_rare" => {
                // Distinct Rare jokers already owned vs the Rare pool size
                // (tag.lua:178-186): when every Rare is owned the tag noops.
                let mut owned: Vec<&str> = Vec::new();
                for m in &self.joker_meta {
                    let is_rare = crate::content::JOKERS
                        .iter()
                        .any(|j| j.key == m.key && j.rarity == 3);
                    if is_rare && !owned.contains(&m.key.as_str()) {
                        owned.push(m.key.as_str());
                    }
                }
                let pool = crate::content::JOKERS.iter().filter(|j| j.rarity == 3).count();
                self.tags[k].triggered = true;
                if pool > owned.len() {
                    trace("TAG:rare");
                    (1.0, "rta")
                } else {
                    return None; // self:nope(); falls through to a normal card
                }
            }
            "tag_uncommon" => {
                self.tags[k].triggered = true;
                trace("TAG:uncommon");
                (0.9, "uta")
            }
            _ => return None,
        };
        let args = CreateCardArgs { rarity: Some(rarity), key_append: append, ..Default::default() };
        let mut card =
            create_card(&mut self.rng, &mut self.item_ctx, "Joker", Area::ShopJokers, &args);
        // card.ability.couponed = true; card:set_cost() -> 0.
        card.couponed = true;
        card.cost = 0;
        Some(card)
    }

    /// tag.lua 'store_joker_modify': the first untriggered edition tag
    /// (Foil / Holographic / Polychrome / Negative) takes a Joker that has no
    /// edition: sets it, coupons it (cost 0) and is consumed.
    fn tag_store_joker_modify(&mut self, card: &mut GenCard) {
        if LEGACY_TAG_NOOPS {
            return;
        }
        if card.edition.is_some() || center_set(&card.center_key) != Some("Joker") {
            return;
        }
        for t in &mut self.tags {
            if t.triggered {
                continue;
            }
            if let Some(ed) = tag_edition(&t.key) {
                trace(match ed {
                    GenEdition::Foil => "TAG:foil",
                    GenEdition::Holo => "TAG:holo",
                    GenEdition::Polychrome => "TAG:polychrome",
                    GenEdition::Negative => "TAG:negative",
                });
                card.edition = Some(ed);
                card.couponed = true;
                card.cost = 0;
                t.triggered = true;
                return;
            }
        }
    }
}

/// Throwaway filler while a queued card is taken out of its slot.
fn placeholder_card() -> GenCard {
    GenCard {
        center_key: String::new(),
        front_key: None,
        edition: None,
        cost: 0,
        todo_pick: None,
        eternal: false,
        perishable: false,
        rental: false,
        seq: 0,
        couponed: false,
    }
}
