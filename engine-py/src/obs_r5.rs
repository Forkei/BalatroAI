//! Observation of env revision 5 (the development log section 21): the
//! columns of `g_r5` and `tok_r5` and the reserved `shop_x` / `pack_x` column.
//!
//! Fairness contract, as for every column since v4: a pure function of what the
//! player can see or read off the game, never reads or advances an RNG stream
//! (the one look-ahead, the Orbital hand of the next ante's tag in the post-boss
//! shop, runs on a CLONE of the RNG and returns what the Run Info tab would
//! draw: `Game::orbital_choices_shown`), and ZERO (not stale) when not
//! applicable. What the Lua shows for each item, and where:
//!
//! * Tier-2 voucher unlocks / discovered tags: the profile. The player knows
//!   what the profile has unlocked (the collection screen); the shop only ever
//!   offers unlocked vouchers, the tag pool only discovered tags.
//! * Boss-reroll state: `reroll_boss_button` (button_callbacks.lua:2784) reads
//!   `used_vouchers` and `round_resets.boss_rerolled`; the Run Info > Vouchers
//!   tab lists the redeemed vouchers, and the button is on screen.
//! * Orbital hand: the Orbital tag's tooltip names the hand
//!   (tag.lua:104-113, UI_definitions.lua:1506-1516; the tags of the next
//!   ante are shown in Run Info during the post-boss shop).
//! * Shop playing cards: a shop card is an ordinary `Card` with its front (rank
//!   and suit), enhancement and edition drawn on it (UI_definitions.lua
//!   create_card_for_shop, `create_card('Base' | 'Enhanced', ...)`).
//! * A shop To Do List: its text prints the target hand (`ability.to_do_poker_hand`,
//!   set when the card is created, card.lua:310-321).
//! * Deck view: `G.UIDEF.view_deck` draws every playing card as a Card (so
//!   Hiker's permanent chips, a debuff and The Pillar's mark show on it); the
//!   "remaining" view greys every card that is not in the draw pile.
//! * Discard composition: that greyed set minus the cards in the hand; cards a
//!   face-down deal sent to the discard pile unseen stay "remaining" (the real
//!   `ability.wheel_flipped` flag survives until the round ends), so they are not
//!   in it.

use crate::core::{fold_card_distribution, hand_type_index, EnvCore, ObsMut};
use crate::spec::*;
use balatro_engine::game::{BlindState, State};
use balatro_engine::item_gen::{center_set, GenCard};

/// Fill the revision-5 fields. Every slice of `o` must be zeroed on entry (the
/// deck-mod columns written by `fill_obs` itself are the only exception).
pub fn fill_r5(env: &EnvCore, o: &mut ObsMut<'_>) {
    let g = &env.game;

    // ---- the profile (kept, like the joker unlock mask, in a finished game) ----
    for (i, &b) in env.voucher_unlock_bits.iter().take(N_UNLOCKABLE_VOUCHERS).enumerate() {
        o.g_r5[R5_VOUCHER_UNLOCK + i] = b as u8 as f32;
    }
    for (i, &b) in env.tag_discovered_bits.iter().take(N_DISCOVERABLE_TAGS).enumerate() {
        o.g_r5[R5_TAG_DISCOVERED + i] = b as u8 as f32;
    }
    if g.state == State::GameOver {
        return;
    }

    // ---- boss reroll ----
    let dc = g.item_ctx.used_vouchers.contains("v_directors_cut");
    let retcon = g.item_ctx.used_vouchers.contains("v_retcon");
    o.g_r5[R5_OWN_DIRECTORS] = dc as u8 as f32;
    o.g_r5[R5_OWN_RETCON] = retcon as u8 as f32;
    o.g_r5[R5_BOSS_REROLLED] = g.boss_rerolled as u8 as f32;
    o.g_r5[R5_BOSS_REROLL_AVAIL] = (retcon || (dc && !g.boss_rerolled)) as u8 as f32;

    // ---- the Orbital tags' hands ----
    // Tags are shown in every state; the hand of an Orbital tag is the draw of
    // the ante the tag belongs to. Right after a boss falls (RoundEval, before
    // `cash_out` redraws) the tags are still the old ante's, whose draws are the
    // stored ones; from the post-boss shop on they are the new ante's.
    let old_tags = g.state == State::RoundEval && g.blind_states[2] == BlindState::Defeated;
    for (k, (tag, col)) in [(&g.tag_small, R5_ORBITAL_SMALL), (&g.tag_big, R5_ORBITAL_BIG)]
        .into_iter()
        .enumerate()
    {
        if tag == "tag_orbital" {
            let hands = if old_tags { g.orbital_choices } else { g.orbital_choices_shown() };
            o.g_r5[col + hand_type_index(hands[k])] = 1.0;
        }
    }

    // ---- shop: playing-card identity, To Do List hand ----
    if let Some(shop) = &g.shop {
        for (i, c) in shop.jokers.iter().take(MAX_SHOP_CARDS).enumerate() {
            fill_shop_playing_card(&mut o.tok_r5[(R5T_SHOP0 + i) * F_CARD..(R5T_SHOP0 + i + 1) * F_CARD], c);
            if let Some(h) = todo_hand(env, c) {
                o.shop_x[i * F_SHOP_X + SX_TODO_HAND] = h;
            }
        }
    }
    if let Some(pack) = &g.pack {
        for (i, item) in pack.cards.iter().take(MAX_PACK).enumerate() {
            if let Some(h) = todo_hand(env, &item.card) {
                o.pack_x[i * F_SHOP_X + SX_TODO_HAND] = h;
            }
        }
    }

    // ---- discard pile composition (the cards the player has seen) ----
    let mut hidden: Vec<(i32, usize, i64, i64, i64)> = env
        .blind_discards
        .iter()
        .map(|c| card_key(c))
        .collect();
    let (rem, aux) = {
        let (a, b) = o.g_r5[R5_DISCARD_REMAINING..].split_at_mut(DECK_REMAINING);
        (a, &mut b[..DECK_AUX])
    };
    let mut known = 0usize;
    for c in &g.discard_pile {
        if let Some(p) = hidden.iter().position(|k| *k == card_key(c)) {
            hidden.swap_remove(p);
            continue;
        }
        fold_card_distribution(rem, aux, c);
        known += 1;
    }
    // the number of known discarded cards, scaled like a deck (up to ~39 seen in 144k steps, more with a big deck)
    aux[0] = known as f32 / 52.0;
}

fn card_key(c: &balatro_engine::card::Card) -> (i32, usize, i64, i64, i64) {
    (
        c.id,
        crate::core::suit_index(c.suit),
        crate::core::enhancement_id(c.enhancement),
        crate::core::seal_id(c.seal),
        crate::core::card_edition_id(c.edition),
    )
}

/// `tok_r5` row of one shop card: the identity of a playing card on offer
/// (`front_key` set; the enhancement is its center, `m_*`; shop cards carry no
/// seal). Zero for every other kind of shop card.
fn fill_shop_playing_card(row: &mut [f32], c: &GenCard) {
    let Some(front) = &c.front_key else { return };
    let b = front.as_bytes();
    let rank = balatro_engine::deck::rank_from_letter(b[2] as char);
    let suit = balatro_engine::deck::suit_from_letter(b[0] as char);
    row[C_PRESENT] = 1.0;
    row[C_RANK + (rank - 2) as usize] = 1.0;
    row[C_SUIT + crate::core::suit_index(suit)] = 1.0;
    row[C_ENH] = crate::core::enhancement_id_from_center(&c.center_key) as f32;
    row[C_ED] = crate::core::gen_edition_id(c.edition) as f32;
}

/// The target hand of an offered To Do List, `(HandType::index() + 1) / 12`;
/// `None` for any other card. The draw index maps onto the visible hands the
/// way `add_joker_from_gencard` does it when the card is bought.
fn todo_hand(env: &EnvCore, c: &GenCard) -> Option<f32> {
    if center_set(&c.center_key) != Some("Joker") {
        return None;
    }
    let pick = c.todo_pick?;
    let pool = env.game.levels.visible_hands_pairs_order();
    (pick >= 1 && pick <= pool.len()).then(|| (pool[pick - 1].index() + 1) as f32 / 12.0)
}
