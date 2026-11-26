//! Known-gaps manifest (adversarial review M6): unimplemented content must
//! be tracked explicitly, so a fixture or replay touching an unported path
//! fails loudly instead of scoring wrong quietly.
//!
//! Regenerate after implementing jokers:
//!   cargo run --example dump_gaps > tests/fixtures/known_gaps_manifest.txt

use balatro_engine::content;
use balatro_engine::jokers::Joker;
use std::collections::BTreeSet;

#[test]
fn joker_gaps_match_manifest() {
    let manifest: BTreeSet<&str> = include_str!("fixtures/known_gaps_manifest.txt")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();

    let actual: BTreeSet<&str> = content::JOKERS
        .iter()
        .filter(|j| Joker::by_key(j.key).is_none())
        .map(|j| j.key)
        .collect();

    let newly_implemented: Vec<_> = manifest.difference(&actual).collect();
    let newly_missing: Vec<_> = actual.difference(&manifest).collect();
    assert!(
        newly_implemented.is_empty() && newly_missing.is_empty(),
        "known-gaps manifest is stale.\nimplemented since manifest: {newly_implemented:?}\n\
         missing but unlisted: {newly_missing:?}\n\
         Regenerate: cargo run --example dump_gaps > tests/fixtures/known_gaps_manifest.txt"
    );

    // Coverage floor: fails if implementations regress.
    let implemented = content::JOKERS.len() - actual.len();
    assert!(
        implemented >= 140,
        "joker coverage regressed: {implemented}/150 implemented"
    );
}

#[test]
fn consumable_coverage_tracked() {
    // Every consumable effect is modeled (consumables.rs + game.rs
    // use_consumable; parity in consumables_parity.rs and
    // game_actions_parity.rs). This pin catches new content appearing in
    // the prototypes without an engine port.
    assert_eq!(content::TAROTS.len(), 22);
    assert_eq!(content::PLANETS.len(), 12);
    assert_eq!(content::SPECTRALS.len(), 18);
    // Vouchers: every effect is modeled. Observatory's planet x1.5 is in
    // scoring.rs / preview.rs; Director's Cut / Retcon are
    // `Game::reroll_boss` / `can_reroll_boss` (the env action for the paid
    // reroll is not wired — no free action-type index in the fixed 17-type
    // layout). Parity: tests/tag_parity.rs.
    // Skip tags: all 24 modeled (`balatro_engine::game::MODELED_TAGS`).
    assert_eq!(content::TAGS.len(), 24);
    for t in content::TAGS {
        assert!(
            balatro_engine::game::tag_is_modeled(t.key),
            "tag {} is not modeled",
            t.key
        );
    }
}
