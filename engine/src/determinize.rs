//! Information-set determinization for hidden-information search (MCTS).
//!
//! A cloned [`Game`] contains the TRUE post-shuffle draw-pile order and the
//! TRUE identity of every face-down card. A search that reads those is
//! *cheating*: it exploits information the deployed agent never has, and — far
//! worse — it POISONS training, because the visit-count policy target would
//! encode secret knowledge the deployed agent lacks (the net would learn to
//! "play as if it could see the next card"). MCTS over a perfect-information
//! clone is therefore unusable for a fair agent.
//!
//! [`Game::determinize`] fixes this by resampling the game into a concrete
//! *world* that is consistent with ONLY the agent's observations:
//!
//! * **Known and preserved:** the multiset of cards not-yet-seen (draw pile +
//!   face-down hand cards), the number and positions of face-down slots, every
//!   face-up card, discards, jokers, money, and all other public state.
//! * **Unknown and resampled:** the *order* of the draw pile, and the
//!   *identity* assigned to each face-down slot.
//!
//! Both are drawn from the SAME pooled multiset that the env's observation
//! exposes via its deck-elimination fold (`core.rs::fold_card_distribution`
//! folds face-down hand cards back into `deck_remaining`). A determinized
//! world is thus indistinguishable, to the agent, from the real one — but its
//! hidden bits are independent of the truth, so the search cannot recover the
//! true card beyond chance. Future chance events (draws, later shuffles, shop
//! and booster generation, probabilistic effects) are resampled per call, so
//! each simulation explores a fresh world; averaging over many determinized
//! simulations is what makes the search a correct information-set search.
//!
//! The op is deterministic in its `seed` (dependency-free internal PRNG) so it
//! is exactly reproducible and testable — see `tests/determinize_parity.rs`
//! for the decisive statistical anti-cheat test.

use crate::card::Card;
use crate::game::Game;

/// SplitMix64 — a tiny, dependency-free PRNG. Used ONLY to permute the
/// determinization pool; game-fidelity RNG stays in [`crate::rng`].
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `[0, n)` (Lemire-free simple modulo; bias is
    /// negligible for our small `n` and irrelevant to correctness of the
    /// search, which only needs an unbiased-enough shuffle).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// In-place Fisher-Yates shuffle.
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

impl Game {
    /// Positions of the face-down cards currently in hand (their identity is
    /// hidden from the agent). Public so search / tests can inspect the
    /// hidden-information footprint of a state.
    pub fn face_down_hand_slots(&self) -> Vec<usize> {
        (0..self.hand.len())
            .filter(|&i| self.hand[i].face_down)
            .collect()
    }

    /// Resample this game into a world consistent with the agent's
    /// observations (see module docs). Mutates in place; `seed` makes it
    /// reproducible. Safe to call on any state — if nothing is hidden it only
    /// reshuffles the (unobservable-order) draw pile and resamples the future.
    ///
    /// **This must only ever be used inside the fair search.** The
    /// perfect-information "god-mode" benchmark deliberately SKIPS it.
    pub fn determinize(&mut self, seed: u64) {
        let face_down: Vec<usize> = self.face_down_hand_slots();

        // Pool = every card whose identity/position the agent cannot pin down:
        // the whole draw pile plus every face-down hand card. This is exactly
        // the multiset the observation's deck-elimination fold reports.
        let mut pool: Vec<Card> =
            Vec::with_capacity(self.deck.cards.len() + face_down.len());
        pool.extend(self.deck.cards.iter().cloned());
        for &i in &face_down {
            pool.push(self.hand[i].clone());
        }

        // Permute pure identities: strip positional / transient flags that
        // belong to a slot, not to a card's identity, so a face-down card and
        // a draw-pile card are freely interchangeable.
        for c in &mut pool {
            c.face_down = false;
            c.forced_selection = false;
        }

        let mut rng = SplitMix64::new(seed ^ 0xD1B5_4A32_D192_ED03);
        rng.shuffle(&mut pool);

        // Re-hide: the first `face_down.len()` pooled cards take the face-down
        // slots (position kept, identity fresh); the rest become the new draw
        // pile in a fresh, unobservable order.
        let mut it = pool.into_iter();
        for &i in &face_down {
            let mut c = it.next().expect("pool >= face-down count by construction");
            c.face_down = true;
            // Face-down and Cerulean Bell's forced_selection never co-occur
            // (one boss per blind), but restore the slot's flag defensively so
            // the world stays consistent with the mask the agent saw.
            c.forced_selection = self.hand[i].forced_selection;
            self.hand[i] = c;
        }
        self.deck.cards = it.collect();

        // Resample the future so probabilistic effects and later generation
        // draw a fresh world rather than replaying the clone's true future.
        self.rng.reseed_for_determinization(seed);
    }
}
