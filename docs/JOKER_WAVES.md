# Joker port waves

**Integration pass (done):** waves are connected — shop/consumable/blind
joker contexts dispatch from game.rs, consumables + booster packs are
fully playable, and waves 6a/6b + the game-actions fixture track
(tools/joker_parity/gen_wave6b.lua, gen_wave7.lua) cover the once-deferred
jokers. 140/150 jokers implemented; the known-gaps manifest tracks the
remaining 10 (Ceremonial Dagger, Loyalty Card, To Do List, Luchador,
Hanging Chad, Hit the Road, Invisible Joker, Driver's License, Chicot,
Perkeo).

Partition of all 150 jokers by mechanism. Wave 1 builds the framework
(sequential); waves 2, 3, 5 are parallel-safe (independent match arms, own
fixture file `joker_vectors_wave<N>.tsv`, own generator
`tools/joker_parity/gen_wave<N>.lua`, own test `joker_parity_wave<N>.rs`);
waves 4 and 6 touch the core loop / need new engine hooks — sequenced.
Each wave agent verifies every effect against the joker's branch in
`vendor/balatro_src/card.lua Card:calculate_joker` and generates its own
oracle fixtures. Conflict rule: a wave agent may only APPEND its dispatch
registration; never edit another wave's arms or shared core files (except
where the wave is explicitly core-touching).

## Wave 1 — framework + flat/conditional basics (28) [agent running]
j_joker, j_jolly..j_droll, j_sly..j_crafty, suit-mult four (greedy/lusty/
wrathful/gluttenous), j_odd_todd, j_even_steven, j_scholar, j_half,
j_misprint, j_green_joker, j_supernova, j_ride_the_bus, j_scary_face,
j_smiley, j_abstract, j_banner, j_mystic_summit.

## Wave 2 — per-card conditionals + counters (parallel-safe, ~30)
j_walkie_talkie, j_fibonacci, j_ancient (needs reset_ancient value in ctx),
j_castle, j_idol (reset_idol), j_mail (reset_mail), j_bloodstone (RNG
'bloodstone'), j_arrowhead, j_onyx_agate, j_rough_gem, j_golden_ticket,
j_wee (scaling), j_photograph, j_baron (held kings), j_shoot_the_moon
(held queens), j_raised_fist (lowest held card — get_nominal ordering,
unique_val convention matters), j_blue_joker (deck count), j_erosion,
j_fortune_teller, j_flash, j_popcorn (round decay — needs end-round hook,
defer decay to wave 6 if hook missing), j_trousers, j_gros_michel (RNG +
extinction flag), j_cavendish, j_business, j_hiker (perma_bonus), j_bull,
j_stone, j_steel_joker.

## Wave 3 — hand-type / state xmult (parallel-safe, ~28)
j_duo, j_trio, j_family, j_order, j_tribe, j_flower_pot, j_seeing_double,
j_blackboard, j_stencil, j_acrobat, j_swashbuckler (sell values),
j_throwback, j_glass (scaling on glass break — read destroyed hook),
j_caino, j_triboulet, j_yorick (discard counter), j_chicot? (boss disable —
defer to wave 6), j_campfire (scaling on sell), j_lucky_cat (scaling on
lucky trigger — reads lucky_trigger flag), j_ramen (decays on discard),
j_seltzer? (retrigger → wave 4), j_castle dup? (in wave 2), j_madness,
j_obelisk, j_hologram (scaling on card add), j_vampire (needs
enhancement-eating hook), j_constellation (planet use), j_card_sharp,
j_red_card, j_ceremonial? (sell/eat — wave 6).
(Wave agent: verify list against card.lua; move anything needing a missing
hook to wave 6 and say so.)

## Wave 4 — retriggers + copying (CORE-TOUCHING, single agent)
j_dusk, j_hack, j_seltzer, j_sock_and_buskin, j_mime (held retrigger),
j_blueprint, j_brainstorm (copy semantics: copy target's calculate with
blueprint context flags — card.lua handles via context.blueprint),
j_baseball (joker-on-joker xmult per uncommon).

## Wave 5 — economy / round hooks (parallel-safe, ~20)
j_golden, j_rocket, j_delayed_grat, j_cloud_9, j_gift, j_to_the_moon,
j_credit_card, j_egg, j_faceless, j_reserved_parking, j_mr_bones (save —
end_round hook exists), j_matador (boss trigger — needs boss effects),
j_satellite (planet history), j_bootstraps, j_ticket dup?, j_rough...
(agent: verify + prune vs card.lua and calculate_dollar_bonus /
end-of-round sites in state_events/evaluate_round.)

## Wave 6 — needs new engine hooks (sequenced after 2-5)
Consumable creation (j_8_ball, j_vagabond, j_superposition, j_seance,
j_cartomancer, j_hallucination), card creation/destruction (j_dna,
j_marble, j_certificate, j_ceremonial, j_trading, j_sixth_sense,
j_midas_mask, j_vampire), pool/probability modifiers (j_oops (probabilities
.normal x2 — scoring.rs prob_normal param exists), j_showman (ctx.showman),
j_smeared/j_four_fingers/j_shortcut/j_pareidolia/j_splash (EvalContext /
scoring flags — partially plumbed), j_burglar/j_juggler/j_troubadour/
j_drunkard/j_merry_andy (hand/discard size), j_chicot/j_luchador (boss
disable), j_invisible (duplication), j_burnt (first discard level-up),
sell-value jokers (j_swashbuckler interplay), j_perkeo (consumable copy).

## Battery requirements per wave
Record score delta AND dollars delta AND joker state string after every
play; economy waves also record round-end/shop events. Waves needing
discards in the battery: green_joker, ramen, yorick, faceless — the wave-2/3
generators must include discard actions (D.discard through the driver) in
their scripts.
