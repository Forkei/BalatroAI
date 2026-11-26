-- The Flint under Steamodded 1.0.0~BETA-1814a.
--
-- Steamodded wraps Blind:modify_hand and assigns the halved chips / mult of The Flint to the GLOBALS only; the scoring
-- parameters (SMODS.Scoring_Parameters.chips / mult .current), which every later `modify` adds to and
-- `calculate_round_score` reads, keep the unhalved base, so the halving is lost as soon as a card or a joker adds anything.
-- Vanilla halves. This shim puts the returned values back into the scoring parameters.
--
-- Install: append it to the mod's entry file (balatrobot's `balatrobot.lua`), after BB_SETTINGS.setup(). Without it the shipped
-- game and the engine differ at The Flint (harness/flint_probe.py checks the shim against the live game;
-- ORACLE_SHIPPED_FLINT=1 makes the headless oracle reproduce the unshimmed game instead).
pcall(function()
  if Blind and Blind.modify_hand and SMODS and SMODS.Scoring_Parameters then
    local smods_modify_hand = Blind.modify_hand
    function Blind:modify_hand(cards, poker_hands, text, mult, hand_chips, scoring_hand)
      local m, c, modded = smods_modify_hand(self, cards, poker_hands, text, mult, hand_chips, scoring_hand)
      if modded and SMODS.Scoring_Parameters.mult and SMODS.Scoring_Parameters.chips then
        SMODS.Scoring_Parameters.mult.current = m
        SMODS.Scoring_Parameters.chips.current = c
      end
      return m, c, modded
    end
  end
end)
