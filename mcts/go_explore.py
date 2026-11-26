"""Policy-guided Go-Explore discovery engine for Balatro (Gold stake).

Motivation (see the task brief): at Gold stake, MCTS does NOT beat the raw
policy (~0.045 win) and even perfect-info god-mode only wins ~0.073. The
bottleneck is not search or hidden info -- the net simply doesn't KNOW the
winning strategies (assembling exponential scoring engines over many shop
rounds). Go-Explore leverages the engine's cheap `clone_state`/`restore_state`
to DISCOVER those strategies by exploration, then (later) teach them to the net.

Classic policy-guided Go-Explore:
  - discretize each state into a strategically-meaningful CELL,
  - keep the BEST snapshot per cell in an archive,
  - repeatedly RETURN to a promising cell, then EXPLORE by sampling actions
    from the policy (with an epsilon uniform-random novelty kick),
  - insert/replace archive entries for every state reached.

Run modes (see main()):
  baseline : best-of-N stochastic-policy rollouts per seed (fair strong baseline)
  explore  : the Go-Explore loop per seed
  both     : baseline then explore, print head-to-head table

Everything is CPU / single-thread-per-worker; parallelism is one process per
seed across the box's cores.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "engine-py", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import (  # noqa: E402
    load_policy, to_torch, OBS_SPECS, MASK_SPECS, actions_to_dicts, action_key,
)
import balatro_env as be  # noqa: E402


# ---------------------------------------------------------------------------
# Cell representation  (THE crux -- single easy-to-change function)
# ---------------------------------------------------------------------------
#
# A cell is a coarse, strategically-meaningful bucketing of a state. We want
# it fine enough to separate a weak engine from a strong one at the same game
# progress, but coarse enough that the archive doesn't explode.
#
#   (ante, phase, blind_in_ante, money_bucket, n_jokers, engine_bucket)
#
#   ante          : the ante number (1..8+) -- primary progress axis.
#   phase         : the game state (BlindSelect / SelectingHand / Shop /
#                   PackOpen / RoundEval). Separates "about to fight" from
#                   "about to shop" -- very different decision structure.
#   blind_in_ante : which blind of the ante (0=small,1=big,2=boss), from
#                   round. Distinguishes progress WITHIN an ante.
#   money_bucket  : log-ish bucket of dollars (economy strength).
#   n_jokers      : number of jokers held (0..5) -- engine size.
#   engine_bucket : log2 bucket of the best single-hand score achieved so far
#                   on the trajectory -- the SCALING strength of the engine.
#                   This is the key axis that separates a state that has
#                   discovered an exponential engine from one that hasn't.
#
# engine_bucket dominates the strategic signal: two states at the same ante
# with the same jokers but wildly different best-hand scores are genuinely
# different strategic positions and must not collapse.

_PHASE_CODE = {
    "BlindSelect": 0, "SelectingHand": 1, "RoundEval": 2,
    "Shop": 3, "PackOpen": 4, "GameOver": 5,
}

# Action-type ids (policy.py `range(17)`).
A_SELECT, A_SKIP, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE_C, A_MOVE_J, \
    A_BUY, A_BUY_USE, A_REROLL, A_OPEN_PACK, A_PICK_PACK, A_SKIP_PACK, \
    A_CASH_OUT, A_END_SHOP, A_REARRANGE = range(17)

# "Build levers": actions that ACQUIRE engine pieces (where synergy is
# assembled). These are the high-leverage, small-action-space decisions that
# uniform-random over the WHOLE (huge) space never reaches -- so on lever
# states we explore aggressively and bias toward actually acquiring.
_ACQUIRE = {A_BUY, A_BUY_USE, A_PICK_PACK, A_USE_C, A_OPEN_PACK}
_LEVER_PHASES = {"Shop", "PackOpen", "BlindSelect"}


# ---------------------------------------------------------------------------
# HINTS: expert domain knowledge about Balatro's exponential scoring engines.
# ---------------------------------------------------------------------------
#
# Pure BLIND discovery cannot find Gold-stake's multiplicative synergies (three
# Go-Explore variants topped out at best-hand ~1e5; Gold wins need 1e6-1e8).
# The `--hints` mode gives the search EXPERT HINTS about WHAT to look for -- the
# known power pieces -- so it actually TRIES assembling them. This is
# EXPLORATION GUIDANCE ONLY: it biases (a) which acquire/reroll action the
# search tries at a lever, and (b) which archive cell it returns to. It does
# NOT touch the reward/objective -- best_score / ante / won stay the sole
# outcome signals, the archive-replacement rule is unchanged, and nothing here
# gates legality or scripts play. The agent still discovers whether these builds
# actually WIN.
#
# The three multiplicative primitives (see content.rs for the ids/effects):
#   * ×mult jokers   -- multiply the total mult (the exponential core)
#   * retrigger jokers -- re-score cards (multiply value when stacked w/ ×mult)
#   * copiers        -- Blueprint/Brainstorm copy the best ×mult joker
# plus the deck-side ×mult: Steel cards (×1.5 held), Glass (×2), and the
# Polychrome (×1.5) / Holographic (+mult) / Negative (free slot) editions.

# ×mult jokers: verified against engine/src/content.rs -- each either carries an
# Xmult in its config_json or is a known ×mult mechanic (e.g. Baron ×1.5/King).
_XMULT_JOKER_KEYS = (
    "j_baron", "j_hologram", "j_obelisk", "j_constellation", "j_vampire",
    "j_lucky_cat", "j_campfire", "j_bloodstone", "j_glass", "j_cavendish",
    "j_card_sharp", "j_ramen", "j_madness", "j_ancient", "j_baseball",
    "j_throwback", "j_flower_pot", "j_blackboard", "j_seeing_double",
    "j_hit_the_road", "j_photograph", "j_steel_joker", "j_acrobat", "j_idol",
    "j_drivers_license", "j_yorick", "j_caino", "j_triboulet", "j_loyalty_card",
    "j_stencil", "j_duo", "j_trio", "j_family", "j_order", "j_tribe",
)
# Retrigger jokers: re-score played/held cards (Seltzer key is j_selzer).
_RETRIGGER_JOKER_KEYS = (
    "j_mime", "j_hack", "j_dusk", "j_hanging_chad", "j_sock_and_buskin",
    "j_selzer",
)
# Copiers: copy the ability of an adjacent/selected joker (double the ×mult).
_COPIER_JOKER_KEYS = ("j_blueprint", "j_brainstorm")
# Consumables that MINT power pieces: Steel/Glass cards, ×mult editions, or a
# strong joker (verified against content.rs TAROTS/SPECTRALS).
_POWER_CONS_KEYS = (
    "c_chariot",    # -> Steel card (×1.5 held)
    "c_justice",    # -> Glass card (×2)
    "c_hex",        # -> Polychrome on a random joker
    "c_ectoplasm",  # -> Negative on a random joker (free slot)
    "c_aura",       # -> Foil/Holo/Poly on a selected card
    "c_cryptid",    # -> 2 copies of a selected card (duplicate a Steel/Glass)
    "c_ankh",       # -> copy a joker
    "c_wraith",     # -> a random Rare joker
    "c_soul",       # -> a Legendary joker
)

# Feature-column ids (engine-py/src/spec.rs + core.rs id maps).
_ED_HOLO, _ED_POLY, _ED_NEG = 2, 3, 4          # S_ED / C_ED / J_ED edition ids
_ENH_GLASS, _ENH_STEEL = 4, 5                  # C_ENH enhancement ids
_POWER_EDITIONS = (_ED_HOLO, _ED_POLY, _ED_NEG)
_POWER_ENH = (_ENH_GLASS, _ENH_STEEL)
_S_ED = 7                                       # shop-row edition column
_C_ENH, _C_ED = 17, 18                          # card-row enhancement/edition cols

_POWER_IDS: dict = {}


def _power_ids() -> dict:
    """Resolve (once, lazily) the catalog ids for the power jokers/consumables
    via the ENGINE's own `catalog_id` -- no hardcoded ids, verified against
    content.rs. Returns dict of frozensets: xmult / retrig / copier / cons and
    their union `jokers`."""
    if not _POWER_IDS:
        cid = be.catalog_id
        xm = {cid(k) for k in _XMULT_JOKER_KEYS} - {0}
        rt = {cid(k) for k in _RETRIGGER_JOKER_KEYS} - {0}
        cp = {cid(k) for k in _COPIER_JOKER_KEYS} - {0}
        co = {cid(k) for k in _POWER_CONS_KEYS} - {0}
        _POWER_IDS.update(xmult=frozenset(xm), retrig=frozenset(rt),
                          copier=frozenset(cp), cons=frozenset(co),
                          jokers=frozenset(xm | rt | cp))
    return _POWER_IDS


def _action_power_score(a: dict, obs: dict) -> float:
    """Priority multiplier for ACQUIRING a power engine-piece via lever action
    `a`. 1.0 = neutral; >1 = a known ×mult / retrigger / copier joker, a
    Steel/Glass card, a power edition, or a piece-minting consumable -- the
    search should preferentially TRY it. Reads only obs feature columns
    (shop/pack/consumable ids + edition/enhancement). Guidance only: never gates
    legality and never enters the reward."""
    ids = _power_ids()
    t = int(a["type"])
    idx = int(a.get("index", -1))
    if t in (A_BUY, A_BUY_USE):
        sid = np.asarray(obs["shop_id"])
        if 0 <= idx < len(sid):
            cid = int(sid[idx])
            ed = int(round(float(np.asarray(obs["shop"])[idx, _S_ED])))
            s = 1.0
            if cid in ids["jokers"]:
                s = 8.0 if (cid in ids["xmult"] or cid in ids["copier"]) else 6.0
            if cid in ids["cons"]:
                s = max(s, 6.0)
            if ed in _POWER_EDITIONS:
                s = max(s, 7.0)
            return s
    elif t == A_PICK_PACK:
        pid = np.asarray(obs["pack_id"])
        if 0 <= idx < len(pid):
            cid = int(pid[idx])
            row = np.asarray(obs["pack"])[idx]
            enh = int(round(float(row[_C_ENH])))
            ed = int(round(float(row[_C_ED])))
            s = 1.0
            if cid in ids["jokers"]:
                s = 8.0 if (cid in ids["xmult"] or cid in ids["copier"]) else 6.0
            if cid in ids["cons"]:
                s = max(s, 6.0)
            if enh in _POWER_ENH:
                s = max(s, 7.0)
            if ed in _POWER_EDITIONS:
                s = max(s, 7.0)
            return s
    elif t == A_USE_C:
        csid = np.asarray(obs["consumables_id"])
        if 0 <= idx < len(csid) and int(csid[idx]) in ids["cons"]:
            return 7.0     # use a Steel/Glass/edition-minting tarot/spectral
    elif t == A_OPEN_PACK:
        return 2.0         # opening packs is how pieces are found -- mild boost
    return 1.0


def _synergy_bonus(joker_sig: tuple) -> float:
    """Additive promise bonus for a cell whose held jokers already form a
    COHERENT exponential engine: count ×mult / retrigger / copier pieces, with
    extra credit for the multiplicative pairings (copier+×mult, retrigger+×mult,
    stacked ×mult). Bounded and small next to the score term (3*log2(score)), so
    it only breaks ties toward engine-assembling states -- exploration bias, not
    reward."""
    if not joker_sig:
        return 0.0
    ids = _power_ids()
    nx = sum(1 for j in joker_sig if j in ids["xmult"])
    nr = sum(1 for j in joker_sig if j in ids["retrig"])
    nc = sum(1 for j in joker_sig if j in ids["copier"])
    b = 2.0 * nx + 1.5 * nr + 2.0 * nc
    if nc and nx:
        b += 4.0          # a copier can double the ×mult joker
    if nr and nx:
        b += 3.0          # retriggers amplify the ×mult scoring
    if nx >= 2:
        b += 3.0          # stacked ×mult compounds
    return b


# ---------------------------------------------------------------------------
# TEMPLATES: multi-round exponential-engine BUILD PLANS (the --templates mode).
# ---------------------------------------------------------------------------
#
# The wall the other modes hit: they DISCOVER linear engines (~1e5) but never
# BUILD the multi-round exponential setups Gold needs (1e6-1e8), because a
# HALF-built exponential engine scores LOW and the score-based archive pruning
# throws it away before it is finished (proven on SOLVE0011: a Baron cell at 47k
# was evicted while a 85k linear cell survived).
#
# A template names the PIECES of a KNOWN exponential Balatro engine (target
# jokers, a deck transformation, a copier + its POSITION). The search uses
# templates ONLY to:
#   (a) PERSIST cells on-track to complete a template -- protect high-progress
#       cells from score-based eviction and preferentially RETURN to them, so a
#       multi-round build survives to completion;
#   (b) at a lever, bias WHICH piece to acquire / reroll-fish / POSITION toward
#       finishing the selected plan (buy the missing core/copier, use the deck-
#       conversion tarot, move the copier adjacent to the xmult joker).
# The REWARD/objective stays OUTCOME-ONLY (win / score / depth): a completed
# engine is judged by its actual score, never by template match. No step
# penalty, no deck-quality shaping enters the reward.
#
# Pieces are resolved to catalog-ids via the engine's own be.catalog_id (never
# hardcoded); each template is dropped if its cores don't resolve (unlock gate).

_TEMPLATE_DEFS = (
    # Steel-hold + Baron (+ Blueprint copying Baron; Mime retriggers held):
    # convert deck toward Steel (The Chariot), hold Kings, Baron ×1.5/King.
    dict(name="steel_baron", cores=("j_baron",), supports=("j_mime",),
         mint=("c_chariot",), enh="steel", deck_target=6, copier=True),
    # Glass cannon: Glass deck (Justice) + Glass Joker (×mult per Glass broken).
    dict(name="glass_cannon", cores=("j_glass",), supports=(),
         mint=("c_justice",), enh="glass", deck_target=6, copier=True),
    # Retrigger stack × a strong flat-×2 (Photograph / Hologram).
    dict(name="retrigger_photo",
         cores=("j_photograph", "j_hologram"),
         supports=("j_sock_and_buskin", "j_dusk", "j_hanging_chad", "j_hack",
                   "j_mime", "j_selzer"),
         mint=(), enh=None, deck_target=0, copier=True),
    # Flush engine: Flower Pot (×3 all suits) / suit-×mult, Smeared for suits.
    dict(name="flush_pot",
         cores=("j_flower_pot", "j_tribe", "j_idol", "j_blackboard"),
         supports=("j_smeared",),
         mint=(), enh=None, deck_target=0, copier=True),
    # Planet scaling + copier: Constellation/Obelisk scale, doubled by a copier.
    dict(name="planet_copier",
         cores=("j_constellation", "j_obelisk"),
         supports=("j_card_sharp", "j_ramen"),
         mint=(), enh=None, deck_target=0, copier=True),
    # Generic: Blueprint/Brainstorm copying the strongest ×mult joker.
    dict(name="xmult_copier",
         cores=("j_baron", "j_photograph", "j_hologram", "j_obelisk",
                "j_constellation", "j_card_sharp", "j_ramen", "j_bloodstone",
                "j_vampire", "j_lucky_cat", "j_triboulet", "j_caino",
                "j_glass", "j_campfire", "j_cavendish"),
         supports=(),
         mint=(), enh=None, deck_target=0, copier=True),
)

# deck_aux enhancement-count columns (spec.rs: deck_aux[3..11] = Bonus, Mult,
# Wild, Glass, Steel, Stone, Gold, Lucky) -> Glass=idx6, Steel=idx7.
_AUX_GLASS, _AUX_STEEL = 6, 7

_TEMPLATES: list = []
_COPIER_DIR: dict = {}


def _copier_dir() -> dict:
    """Blueprint/Brainstorm catalog-ids (for POSITIONING: Blueprint copies the
    joker to its RIGHT, Brainstorm copies the LEFTMOST -- verified in
    engine/src/jokers.rs calculate_joker_effects)."""
    if not _COPIER_DIR:
        _COPIER_DIR["bp"] = be.catalog_id("j_blueprint")
        _COPIER_DIR["bs"] = be.catalog_id("j_brainstorm")
    return _COPIER_DIR


def _templates() -> list:
    """Resolve (once) the template library to catalog-ids via be.catalog_id.
    Drops templates whose cores don't resolve under the current unlock."""
    if not _TEMPLATES:
        cid = be.catalog_id
        cop = _power_ids()["copier"]
        for d in _TEMPLATE_DEFS:
            cores = frozenset(cid(k) for k in d["cores"]) - {0}
            if not cores:
                continue
            _TEMPLATES.append(dict(
                name=d["name"], cores=cores,
                supports=frozenset(cid(k) for k in d["supports"]) - {0},
                mint=frozenset(cid(k) for k in d["mint"]) - {0},
                enh=d["enh"], deck_target=d["deck_target"],
                copier=(cop if d["copier"] else frozenset())))
    return _TEMPLATES


def _deck_enh_count(obs: dict, enh) -> float:
    da = np.asarray(obs["deck_aux"])
    if enh == "steel" and len(da) > _AUX_STEEL:
        return float(da[_AUX_STEEL])
    if enh == "glass" and len(da) > _AUX_GLASS:
        return float(da[_AUX_GLASS])
    return 0.0


def _positioned(order, cores) -> bool:
    """True if a copier is placed so it COPIES a core: Blueprint (copies the
    joker to its right) has a core immediately right; Brainstorm (copies the
    leftmost joker) is not itself leftmost and a core sits at index 0."""
    cd = _copier_dir()
    for i, j in enumerate(order):
        if j == cd["bp"] and i + 1 < len(order) and order[i + 1] in cores:
            return True
        if j == cd["bs"] and order and order[0] in cores and i != 0:
            return True
    return False


def _template_names() -> list:
    return [t["name"] for t in _templates()]


def _state_progress(obs: dict, commit=None):
    """Assembly progress of the BEST-matching template for this state (or of the
    COMMITTED template when `commit` is given), as a fraction in [0,1] over the
    template's milestones (core held / deck converted / copier held / copier
    positioned / support held). Returns (progress, template_name, missing_ids,
    cores). EXPLORATION/RETENTION signal only -- never enters the reward.

    commit: when set to a template name, progress/missing are measured for THAT
    template only (even at 0 progress). This makes a seed COMMIT to and pursue a
    specific exponential plan across many rounds -- the greedy best-match instead
    always collapses to the easiest-to-half-build template (lone ×mult + copier),
    which is linear (~1e5) and never triggers the deck conversion that the
    exponential steel/glass engines need."""
    order = [int(x) for x in np.asarray(obs["jokers_id"]) if x != 0]
    held = set(order)
    ids = _power_ids()
    best = (-1.0 if commit else 0.0, None, frozenset(), frozenset())
    for t in _templates():
        if commit and t["name"] != commit:
            continue
        got = []
        tot = []
        missing = set()
        has_core = bool(held & t["cores"])
        tot.append(1.0); got.append(1.0 if has_core else 0.0)
        if not has_core:
            missing |= t["cores"]
        if t["enh"]:
            n = _deck_enh_count(obs, t["enh"])
            frac = min(1.0, n / max(1, t["deck_target"]))
            tot.append(1.0); got.append(frac)
            if frac < 1.0:
                missing |= t["mint"]
        if t["copier"]:
            has_cp = bool(held & t["copier"])
            tot.append(1.0); got.append(1.0 if has_cp else 0.0)
            if not has_cp:
                missing |= t["copier"]
            else:
                tot.append(1.0)
                got.append(1.0 if _positioned(order, t["cores"]) else 0.0)
        if t["supports"]:
            tot.append(1.0)
            got.append(1.0 if (held & t["supports"]) else 0.0)
            if not (held & t["supports"]):
                missing |= t["supports"]
        prog = sum(got) / sum(tot) if tot else 0.0
        if prog > best[0]:
            best = (prog, t["name"], frozenset(missing - held), t["cores"])
    if best[1] is None:                      # commit name unmatched (defensive)
        return (0.0, commit, frozenset(), frozenset())
    return (max(0.0, best[0]),) + best[1:]


def _opt_target_id(a: dict, obs: dict):
    """Catalog-id of the card an acquire action would take (shop buy / pack pick
    / consumable use), or None."""
    t = int(a["type"])
    idx = int(a.get("index", -1))
    if t in (A_BUY, A_BUY_USE):
        arr = np.asarray(obs["shop_id"])
    elif t == A_PICK_PACK:
        arr = np.asarray(obs["pack_id"])
    elif t == A_USE_C:
        arr = np.asarray(obs["consumables_id"])
    else:
        return None
    return int(arr[idx]) if 0 <= idx < len(arr) else None


def _positioning_move(obs: dict, legal, cores):
    """A legal MoveJoker action that makes a held copier COPY a held core, or
    None. Reuses the engine's own move legality; evaluates each candidate by
    replaying the list move on the joker-id order."""
    order = [int(x) for x in np.asarray(obs["jokers_id"]) if x != 0]
    ids = _power_ids()
    if not (set(order) & ids["copier"]) or not (set(order) & cores):
        return None
    if _positioned(order, cores):
        return None
    for a in legal:
        if int(a["type"]) != A_MOVE_J:
            continue
        fr, to = int(a.get("index", -1)), int(a.get("to", -1))
        if not (0 <= fr < len(order)):
            continue
        new = order[:]
        j = new.pop(fr)
        new.insert(min(max(to, 0), len(new)), j)
        if _positioned(new, cores):
            return a
    return None


def _enh_bucket(obs: dict) -> int:
    """Coarse count of ×mult-enhanced deck cards (Steel + Glass), so that DECK-
    CONVERSION progress creates distinct archive cells and a converted-deck state
    is not collapsed/overwritten by an unconverted one at the same joker set."""
    da = np.asarray(obs["deck_aux"])
    if len(da) <= _AUX_STEEL:
        return 0
    return min(10, int(round(float(da[_AUX_GLASS]) + float(da[_AUX_STEEL]))))


# Promise weight for template assembly progress: a fully-assembled template adds
# ~2 antes' worth of promise so on-track cells are RETURNED TO and (via the
# eviction guard) not pruned. Retention/selection bias only -- not the reward.
_TPL_W = 8.0
_TPL_PROTECT = 0.66  # cells at/above this assembly fraction resist eviction
                     # (a lone ×mult core is ~0.5; core+copier or core+converting
                     # deck clears the bar -- those are the builds worth keeping).


def _money_bucket(d: int) -> int:
    if d <= 0:
        return 0
    return min(8, 1 + int(math.log2(d + 1)))  # 0,1,2,4,8,16,32,64,128+ -> 0..8


def _engine_bucket(best_score: float) -> int:
    if best_score <= 1.0:
        return 0
    # ~half-octave buckets (2x the resolution of log2) so INCREMENTAL engine
    # gains create/promote cells and the engine-building gradient is preserved
    # -- this is the axis Go-Explore must climb to break a deep boss wall.
    # Score can grow astronomically so cap to keep the archive bounded.
    return min(80, int(2.0 * math.log2(best_score)))


def cell_key(info: dict, best_score: float, n_jokers: int,
             joker_sig: tuple = (), enh_bucket: int = 0) -> tuple:
    """Discretize a state into its archive cell. Change me to re-shape the
    exploration frontier."""
    ante = int(info.get("ante", 0))
    rnd = int(info.get("round", 0))
    blind_in_ante = (rnd - 1) % 3 if rnd > 0 else 0
    phase = _PHASE_CODE.get(info.get("state", ""), 9)
    return (
        ante,
        phase,
        blind_in_ante,
        _money_bucket(int(info.get("dollars", 0))),
        min(5, int(n_jokers)),
        _engine_bucket(best_score),
        joker_sig,  # engine ARCHETYPE: sorted joker center-ids (see _joker_sig)
        enh_bucket,  # deck-conversion progress (Steel+Glass), 0 unless templates
    )


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------

@dataclass
class Entry:
    snapshot: object                       # BalatroState from clone_state()
    trajectory: list                       # action dicts from reset
    best_score: float                      # best single-hand score on the way
    ante: int
    won: bool
    visits: int = 0
    growth: float = 1.0                    # multiplicative jump that first reached
                                           # this cell's score (fingerprint of a
                                           # synergy firing) -- see --scale mode.
    hot_bonus: float = 0.0                 # promise boost for branches that just
                                           # showed a big multiplicative jump.
    tprogress: float = 0.0                 # template assembly fraction [0,1]
                                           # (--templates); 0 in other modes.
    tname: object = None                   # name of the best-matching template
                                           # (--templates); for reporting only.

    def promise(self, scale: bool = False) -> float:
        # TEMPLATES: on-track cells (high assembly fraction) are more promising
        # to RETURN to so the multi-round build gets finished. tprogress is 0
        # outside --templates, so this term is inert in every other mode.
        tpl = _TPL_W * self.tprogress
        if scale:
            # SCALE mode (Change: ride exponential branches). log2(best_score)
            # DOMINATES so the search obsessively develops the single strongest-
            # scoring engine deeper instead of spreading across antes -- because
            # multiplicative scaling compounds WITHIN one engine. Ante is only a
            # mild tiebreak; hot_bonus concentrates return-visits on branches
            # that just multiplied (score x>=2 from one transition).
            return (3.0 * math.log2(max(self.best_score, 1.0))
                    + 0.5 * self.ante + self.hot_bonus + tpl)
        # Deeper ante and stronger engine are more promising to return to.
        return self.ante * 4.0 + _engine_bucket(self.best_score) * 0.5 + tpl


def _hot_bonus(growth: float) -> float:
    """Promise boost for a cell first reached via a multiplicative score jump.
    growth is (this play's score / previous best-hand score). A x>=2 jump is the
    fingerprint of hitting a synergy (retrigger loop / xmult stack); ride it."""
    if growth < 2.0:
        return 0.0
    return min(15.0, 4.0 * math.log2(growth))   # x2->4  x4->8  x8->12  cap 15


def _n_jokers(obs: dict) -> int:
    return int(np.count_nonzero(np.asarray(obs["jokers_id"])))


def _joker_sig(obs: dict) -> tuple:
    """Engine archetype signature: sorted tuple of the non-zero joker catalog
    ids currently held. Keeps distinct joker *sets* in distinct cells so two
    ante-5 states with the same score bucket but different jokers (e.g. a
    mult-scaling build vs a flat build) don't collapse and steal each other's
    exploration budget."""
    j = np.asarray(obs["jokers_id"])
    return tuple(sorted(int(x) for x in j if x != 0))


# ---------------------------------------------------------------------------
# Policy sampling
# ---------------------------------------------------------------------------

def _policy_action(pol, dev, env, legal, legal_keys):
    """Sample one action dict from the policy (stochastic). Falls back to a
    uniform-random legal action if the net emits an illegal/None action."""
    obs, mask = env.obs(), env.masks()
    ot = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, dev)
    mt = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, dev)
    out = pol.act(ot, mt, greedy=False)
    d = actions_to_dicts(
        out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
        out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
        out["a_ntgt"].cpu().numpy(),
        np.asarray(obs["consumables_id"])[None], np.asarray(obs["pack_id"])[None],
    )[0]
    if d is None or action_key(d) not in legal_keys:
        return random.choice(legal)
    return d


def _targeted_action(pol, dev, env, info, legal, rng, hand_sample_p=0.30,
                     scale=False, hints=False, templates=False, commit=None):
    """Phase-aware exploration action (Change 2).

    Build-lever states (Shop / PackOpen / BlindSelect, or any state where a
    consumable can be used) have SMALL, high-impact legal sets -- we explore
    them aggressively with a weighted-random pick biased toward ACQUIRING
    pieces (buy / buy-and-use / pick-pack / use-consumable / open-pack), so
    over repeated returns the search actually TRIES the synergy buys the weak
    net never picks. Progression actions (end-shop / skip / cash-out) keep a
    small weight so the game still advances.

    Hand-selection states (Play / Discard) have a huge, low-impact action
    space once an engine exists -- we mostly follow the policy (greedy), with a
    little stochastic sampling for variety, and never burn budget on uniform
    card combos."""
    types = [int(a["type"]) for a in legal]
    state = info.get("state", "")
    lever = (state in _LEVER_PHASES) or (A_USE_C in types)
    if lever:
        # scale mode fishes HARDER: acquires and (money-funded) rerolls get much
        # higher weight so from a top-score cell the search aggressively acquires
        # the pieces that could MULTIPLY the engine and rerolls to fish for them.
        w_acq = 5.0 if scale else 3.0
        w_rer = 3.5 if scale else 1.6
        # HINTS: read the shop/pack once so we can up-weight acquiring the KNOWN
        # power pieces (×mult / retrigger / copier jokers, Steel/Glass cards,
        # power editions, piece-minting tarots) and reroll-FISH when none is
        # offered. Exploration bias only -- every legal action keeps positive
        # weight so the search still tries (and the OUTCOME still judges) the
        # non-hinted lines.
        obs_h = env.obs() if (hints or templates) else None
        # TEMPLATES: identify the state's best-matching template and its missing
        # pieces so within-rollout lever steps also lean toward FINISHING it
        # (buy/use the missing core/copier/deck-conversion piece) and toward
        # POSITIONING a held copier onto a held core. Exploration bias only.
        t_missing = frozenset()
        t_cores = frozenset()
        if templates:
            _p, _tn, t_missing, t_cores = _state_progress(obs_h, commit=commit)
        any_power = False
        w = []
        for a in legal:
            t = int(a["type"])
            if t in _ACQUIRE:
                base = w_acq           # force trying synergy buys/picks
            elif t in (A_SELECT, A_SKIP):
                base = 2.0             # blind choice: both worth trying
            elif t == A_REROLL:
                base = w_rer           # reroll-to-FISH for synergy pieces (costs $
                                       # but is how winning engines are found)
            elif t == A_MOVE_J and templates:
                base = 0.6             # raised below if it improves positioning
            else:                      # end_shop / skip_pack / cash_out / sell / move
                base = 0.6
            if hints and t in _ACQUIRE:
                ps = _action_power_score(a, obs_h)
                base *= ps
                if ps > 1.0:
                    any_power = True
            if templates:
                if t in _ACQUIRE and _opt_target_id(a, obs_h) in t_missing:
                    base *= 6.0        # acquire the missing template piece
                    any_power = True
                elif t == A_MOVE_J and t_cores:
                    mv = _positioning_move(obs_h, [a], t_cores)
                    if mv is not None:
                        base *= 12.0   # snap the copier onto the ×mult joker
            w.append(base)
        if hints:
            # If a power piece is on offer, TAKE it (damp rerolling past it);
            # otherwise fish harder for one in the next shop.
            for i, a in enumerate(legal):
                if int(a["type"]) == A_REROLL:
                    w[i] *= 0.25 if any_power else 3.0
        tot = sum(w)
        r = rng.random() * tot
        acc = 0.0
        for a, wi in zip(legal, w):
            acc += wi
            if acc >= r:
                return a
        return legal[-1]
    # hand-selection: mostly greedy policy, occasional sample
    legal_keys = {action_key(x) for x in legal}
    if rng.random() < hand_sample_p:
        return _policy_action(pol, dev, env, legal, legal_keys)
    return _greedy_action(pol, dev, env, legal, legal_keys)


# ---------------------------------------------------------------------------
# Baseline: best-of-N stochastic policy rollouts
# ---------------------------------------------------------------------------

def policy_game(pol, dev, seed, cfg, max_steps=600, greedy=False):
    env = be.BalatroEnv(cfg)
    env.reset(seed)
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        if len(legal) == 1:
            env.step(legal[0]); steps += 1; continue
        legal_keys = {action_key(a) for a in legal}
        a = _policy_action(pol, dev, env, legal, legal_keys) if not greedy \
            else _greedy_action(pol, dev, env, legal, legal_keys)
        env.step(a); steps += 1
    f = env.info()
    return {"won": bool(f.get("won", False)), "ante": int(f.get("ante", 0))}


def _greedy_action(pol, dev, env, legal, legal_keys):
    obs, mask = env.obs(), env.masks()
    ot = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, dev)
    mt = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, dev)
    out = pol.act(ot, mt, greedy=True)
    d = actions_to_dicts(
        out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
        out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
        out["a_ntgt"].cpu().numpy(),
        np.asarray(obs["consumables_id"])[None], np.asarray(obs["pack_id"])[None],
    )[0]
    if d is None or action_key(d) not in legal_keys:
        return legal[0]
    return d


def policy_rollout_collect(pol, dev, seed, cfg, max_steps=600, templates=False,
                           commit=None):
    """Play ONE full stochastic-policy game, snapshotting every DECISION state
    (>=2 legal actions) along the way. Returns (result, records) where each
    record is a ready-to-seed archive candidate. This is Change 1: instead of
    re-discovering shallow play, Go-Explore starts from the states the policy
    actually reaches -- including its deepest frontier -- and pushes BEYOND."""
    env = be.BalatroEnv(cfg)
    obs, mask, info = env.reset(seed)
    steps = 0
    best_score = 0.0
    traj: list = []
    records: list = []
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        if len(legal) >= 2:
            tprog, tnm = (_state_progress(obs, commit=commit)[:2] if templates
                          else (0.0, None))
            eb = _enh_bucket(obs) if templates else 0
            records.append(dict(
                snapshot=env.clone_state(), traj=list(traj),
                best_score=best_score, ante=int(info.get("ante", 0)),
                won=bool(info.get("won", False)), tprogress=tprog, tname=tnm,
                ckey=cell_key(info, best_score, _n_jokers(obs), _joker_sig(obs),
                              eb),
            ))
            legal_keys = {action_key(a) for a in legal}
            a = _policy_action(pol, dev, env, legal, legal_keys)
        else:
            a = legal[0]
        obs, _r, _t, _tr, mask, info = env.step(a)
        steps += 1
        traj.append(a)
        lp = info.get("last_play")
        if lp:
            best_score = max(best_score, float(lp.get("score", 0.0)))
    return ({"won": bool(info.get("won", False)),
             "ante": int(info.get("ante", 0))}, records)


# ---------------------------------------------------------------------------
# Go-Explore loop (one seed)
# ---------------------------------------------------------------------------

def _select_cell(archive, rng, tau=3.0, scale=False, lever_only=False,
                 hints=False):
    """Weighted selection strongly concentrated on the FRONTIER: cells whose
    promise (deep ante + strong engine) is near the current best, damped by
    visit count so we still spread among comparable cells and kick rarely-
    visited ones. A softmax with temperature `tau` over promise makes cells
    more than ~2*tau below the best-promise negligible -- this is what pushes
    the exploration frontier deeper instead of re-churning shallow cells.

    scale=True: use the score-dominant promise so selection concentrates on the
    strongest-scoring engine (and, via hot_bonus, on branches that just
    multiplied). lever_only=True restricts to Shop/PackOpen/BlindSelect cells --
    used to FISH for multiplier pieces from the top-score engine's shops (you can
    only acquire at a lever), which is where the engine actually grows. Returns
    None if lever_only and no lever cells exist yet."""
    keys = list(archive.keys())
    if lever_only:
        keys = [k for k in keys if k[1] in (0, 3, 4)]
        if not keys:
            return None
    # HINTS: add a bounded synergy bonus (from the cell's held-joker signature,
    # k[6]) so return-visits concentrate on states that are ASSEMBLING a
    # coherent exponential engine. Bias on WHERE to explore from -- the promise
    # here selects return targets only; the reward/archive rule is untouched.
    proms = [archive[k].promise(scale) + (_synergy_bonus(k[6]) if hints else 0.0)
             for k in keys]
    maxp = max(proms)
    # scale: slightly stronger visit-damping decay so we develop the top engine
    # deeper, but NOT the pathological ^0.3 that starves broad shop enumeration.
    dexp = 0.45 if scale else 0.5
    weights = [math.exp((p - maxp) / tau) / ((1.0 + archive[k].visits) ** dexp)
               for k, p in zip(keys, proms)]
    tot = sum(weights)
    r = rng.random() * tot
    acc = 0.0
    for k, w in zip(keys, weights):
        acc += w
        if acc >= r:
            return k
    return keys[-1]


# ---------------------------------------------------------------------------
# STRONG discovery levers (v3): systematic build-space exploration
# ---------------------------------------------------------------------------
#
# The v2 failure mode on HARD seeds is that weighted-random shop exploration
# never assembles a strong-enough engine before the boss wall. These levers
# give the search more ABILITY to try engine-builds (not strategy prescription):
#   1. Systematic enumeration of the affordable acquire options at a lever cell
#      (round-robin across returns), instead of one weighted-random sample.
#   2. Reroll-fishing: reroll (when affordable) is an enumerable option, so the
#      search fishes for a key joker the first shop didn't offer. Bounded by
#      money via the engine's own affordability gate.
#   3. Cross-ante backtracking: when the frontier stalls at a boss wall, return
#      to EARLIER-ante shop cells and build a stronger engine there.
# Outcome-only: nothing here says WHICH item to buy -- it only makes the search
# TRY every legal buy/reroll and lets the depth/score/win outcome decide.

def _enum_options(legal, allow_reroll=True):
    """Distinct high-impact FIRST-actions to systematically enumerate at a lever
    (Shop / PackOpen / BlindSelect) cell: every affordable acquire
    (buy / buy_use / pick_pack / use_consumable / open_pack) plus, if affordable,
    a reroll. Deterministic order (by action_key) so successive returns to the
    same cell round-robin through ALL options rather than sampling one with
    replacement."""
    opts = [a for a in legal if int(a["type"]) in _ACQUIRE]
    if allow_reroll:
        opts += [a for a in legal if int(a["type"]) == A_REROLL]
    opts.sort(key=action_key)
    return opts


def _is_lever_state(info, legal):
    types = [int(a["type"]) for a in legal]
    return (info.get("state", "") in _LEVER_PHASES) or (A_USE_C in types)


def _select_cell_backtrack(archive, rng, frontier_ante, tau=3.0):
    """Cross-ante backtracking selection (lever 3). Among Shop/PackOpen/
    BlindSelect cells at EARLIER antes than the stalled frontier, prefer those
    with the strongest engine-so-far (best chance to grow past the wall on a
    re-attempt), damped by visits so we spread the rebuild effort. Returns None
    if there are no earlier-ante lever cells yet (caller falls back to frontier
    selection)."""
    cands = [(k, e) for k, e in archive.items()
             if k[1] in (0, 3, 4) and e.ante < frontier_ante]
    if not cands:
        return None
    proms = [float(_engine_bucket(e.best_score)) for _, e in cands]
    maxp = max(proms)
    weights = [math.exp((p - maxp) / tau) / math.sqrt(1.0 + e.visits)
               for (_, e), p in zip(cands, proms)]
    tot = sum(weights)
    if tot <= 0:
        return cands[rng.randrange(len(cands))][0]
    r = rng.random() * tot
    acc = 0.0
    for (k, _e), w in zip(cands, weights):
        acc += w
        if acc >= r:
            return k
    return cands[-1][0]


def explore_seed(seed, cfg, ckpt, dev, iterations, K, epsilon,
                 time_cap, tries=20, archive_cap=20000, log=None,
                 return_archive=False, strong=False, backtrack_stall=40,
                 backtrack_p=0.5, allow_reroll=True, scale=False, hints=False,
                 templates=False, commit=None):
    """Run the full per-seed pipeline: (1) N policy rollouts -> baseline stats
    + archive seeding, then (2) the targeted Go-Explore loop from that seeded
    frontier. Returns (baseline, gx).

    scale=True: exponential-scaling-seeking discovery. Implies the `strong`
    build-space levers (systematic shop/pack enumeration + reroll-fishing) and
    additionally (a) selects cells by a score-dominant promise, (b) detects
    multiplicative score jumps (a synergy firing) and heavily prioritizes
    returning to and extending those branches, (c) fishes harder from the top-
    score frontier. Purely outcome-driven -- best-hand score IS the objective.

    hints=True: `--hints` expert-guided EXPLORATION (see the HINTS block up top).
    Biases which acquire/reroll the search tries at levers toward the known
    power pieces (×mult / retrigger / copier jokers, Steel/Glass cards, power
    editions, piece-minting tarots) and biases return-visits toward cells that
    are assembling a coherent engine. Composes with --strong/--scale. Guidance
    only -- the reward/objective and archive rule stay outcome-only."""
    strong = strong or scale or templates   # templates ride on the lever machinery
    torch.set_num_threads(1)
    rng = random.Random(hash(seed) & 0xffffffff)
    random.seed(hash(seed) & 0xffffffff)
    pol = load_policy(ckpt, dev)
    env = be.BalatroEnv(cfg)

    archive: dict = {}
    hot_seen = [0]                          # count of x>=2 multiplicative jumps

    def consider(ck, snapshot, traj, best_score, ante, won, growth=1.0,
                 tprogress=0.0, tname=None):
        old = archive.get(ck)
        if old is None or (ante, best_score) > (old.ante, old.best_score):
            e = Entry(snapshot, list(traj), best_score, ante, won)
            if scale:
                e.growth = growth
                e.hot_bonus = _hot_bonus(growth)
            e.tprogress = tprogress
            e.tname = tname
            archive[ck] = e
            return True
        # keep the highest assembly fraction seen for this cell (retention)
        if old is not None and tprogress > old.tprogress:
            old.tprogress = tprogress
            old.tname = tname
        return False

    # ---- Change 1: baseline rollouts + archive seeding -------------------
    t_base = time.time()
    antes, won_any = [], False
    n_seeded = 0
    for _ in range(tries):
        res, records = policy_rollout_collect(pol, dev, seed, cfg,
                                              templates=templates, commit=commit)
        antes.append(res["ante"])
        won_any = won_any or res["won"]
        for rec in records:
            if consider(rec["ckey"], rec["snapshot"], rec["traj"],
                        rec["best_score"], rec["ante"], rec["won"],
                        tprogress=rec.get("tprogress", 0.0),
                        tname=rec.get("tname")):
                n_seeded += 1
    base = {"best_of_1": antes[0] if antes else 0,
            "best_ante": max(antes) if antes else 0,
            "mean_ante": (sum(antes) / len(antes)) if antes else 0.0,
            "won": won_any, "base_secs": time.time() - t_base}

    best = {"ante": base["best_ante"], "won": won_any,
            "score": max((e.best_score for e in archive.values()), default=0.0),
            "seeded_cells": len(archive), "jokers": (), "max_growth": 1.0,
            "win_jokers": (), "template": None, "tprogress": 0.0,
            "peak_tprogress": max((e.tprogress for e in archive.values()),
                                  default=0.0)}

    # ---- Change 2: targeted Go-Explore loop ------------------------------
    t0 = time.time()
    it = steps_done = 0
    stall = 0            # iterations since best ante/score last improved (lever 3)
    while it < iterations and (time.time() - t0) < time_cap:
        it += 1
        # Lever 3: when the frontier stalls at a wall, preferentially return to
        # an EARLIER-ante shop cell and rebuild a stronger engine there.
        ck = None
        if strong and stall >= backtrack_stall and rng.random() < backtrack_p:
            ck = _select_cell_backtrack(archive, rng, best["ante"])
        # scale: most returns FISH from the strongest-engine shop/pack/blind
        # cells (the only place the engine can acquire a multiplier), scored by
        # the score-dominant promise -- this concentrates the reroll/enumeration
        # budget on growing the best engine rather than replaying combat.
        if ck is None and scale and rng.random() < 0.7:
            ck = _select_cell(archive, rng, scale=True, lever_only=True, hints=hints)
        if ck is None:
            ck = _select_cell(archive, rng, scale=scale, hints=hints)
        entry = archive[ck]
        n_visit = entry.visits
        entry.visits += 1
        env.restore_state(entry.snapshot)
        traj = list(entry.trajectory)
        best_score = entry.best_score
        improved = False

        # Lever 1+2: systematically enumerate the affordable acquire/reroll
        # options at THIS lever cell -- round-robin by visit count so every
        # legal buy (and a reroll) gets tried across repeated returns, instead
        # of one weighted-random sample that may never reach the key piece.
        forced_first = None
        if strong and not env.done:
            legal0 = env.legal_actions()
            info0 = env.info()
            if legal0 and _is_lever_state(info0, legal0):
                opts = _enum_options(legal0, allow_reroll=allow_reroll)
                if templates:
                    # TEMPLATES: PLAN toward the state's best-matching template.
                    # Priority order (cycled across returns so every option is
                    # tried): (1) POSITION a held copier onto a held core;
                    # (2) acquire a MISSING piece that IS offered this shop/pack
                    #     (core / copier / deck-conversion tarot / support);
                    # (3) reroll-FISH for a missing core/copier when none offered;
                    # (4) fall back to round-robining the ordinary options.
                    # All still legal moves -- the OUTCOME (score/win) judges it.
                    obs0 = env.obs()
                    _p0, _tn0, miss0, cores0 = _state_progress(obs0, commit=commit)
                    mv = _positioning_move(obs0, legal0, cores0)
                    t_acq = [o for o in opts
                             if _opt_target_id(o, obs0) in miss0]
                    rerolls = [o for o in opts if int(o["type"]) == A_REROLL]
                    if mv is not None:
                        forced_first = mv
                    elif t_acq:
                        forced_first = t_acq[n_visit % len(t_acq)]
                    elif rerolls and miss0 and (n_visit % 2 == 0):
                        forced_first = rerolls[0]
                    elif len(opts) >= 2:
                        forced_first = opts[n_visit % len(opts)]
                elif hints and opts:
                    # HINTS: enumerate the POWER acquires first (cycle through
                    # them across returns); if none is offered, alternate between
                    # reroll-FISHING for one and round-robining the ordinary
                    # options (so economy/utility buys still happen).
                    obs0 = env.obs()
                    power_opts = [o for o in opts
                                  if _action_power_score(o, obs0) > 1.0]
                    rerolls = [o for o in opts if int(o["type"]) == A_REROLL]
                    if power_opts:
                        forced_first = power_opts[n_visit % len(power_opts)]
                    elif rerolls and (n_visit % 2 == 0):
                        forced_first = rerolls[0]
                    elif len(opts) >= 2:
                        forced_first = opts[n_visit % len(opts)]
                elif len(opts) >= 2:
                    forced_first = opts[n_visit % len(opts)]

        for _k in range(K):
            if env.done:
                break
            legal = env.legal_actions()
            if not legal:
                break
            info = env.info()
            if _k == 0 and forced_first is not None:
                fk = action_key(forced_first)
                a = next((x for x in legal if action_key(x) == fk), None) \
                    or _targeted_action(pol, dev, env, info, legal, rng,
                                        scale=scale, hints=hints,
                                        templates=templates, commit=commit)
            elif len(legal) == 1:
                a = legal[0]
            else:
                a = _targeted_action(pol, dev, env, info, legal, rng,
                                     scale=scale, hints=hints,
                                     templates=templates, commit=commit)
            obs, _r, _term, _trunc, mask, info = env.step(a)
            steps_done += 1
            traj.append(a)
            # Scaling-rate detection: a single play whose score is >=2x the prior
            # best-hand score is the fingerprint of a synergy firing (retrigger
            # loop / xmult stack). Record the growth so the resulting cell is
            # marked HOT and heavily re-prioritized (ride the exponential branch).
            growth = 1.0
            lp = info.get("last_play")
            if lp:
                ps = float(lp.get("score", 0.0))
                if ps > best_score:
                    if best_score > 1.0:
                        growth = ps / best_score
                    best_score = ps
                    if growth >= 2.0:
                        hot_seen[0] += 1
            if templates:
                tprog, tname, _miss, _cores = _state_progress(obs, commit=commit)
                eb = _enh_bucket(obs)
            else:
                tprog, tname, eb = 0.0, None, 0
            ck2 = cell_key(info, best_score, _n_jokers(obs), _joker_sig(obs), eb)
            ante = int(info.get("ante", 0))
            won = bool(info.get("won", False))
            consider(ck2, env.clone_state(), traj, best_score, ante, won, growth,
                     tprogress=tprog, tname=tname)
            if ante > best["ante"] or best_score > best["score"] or (won and not best["won"]):
                improved = True
            if best_score > best["score"]:
                best["score"] = best_score
                best["jokers"] = _joker_sig(obs)   # engine behind the top score
                if templates:
                    best["template"] = tname       # plan the top engine matched
                    best["tprogress"] = tprog
            if templates and tprog > best["peak_tprogress"]:
                best["peak_tprogress"] = tprog
            if scale and growth > best["max_growth"]:
                best["max_growth"] = growth
            best["ante"] = max(best["ante"], ante)
            if won and not best["win_jokers"]:
                best["win_jokers"] = _joker_sig(obs)  # engine that WON the run
            best["won"] = best["won"] or won
            if won:
                break
        stall = 0 if improved else stall + 1

        if len(archive) > archive_cap:
            # TEMPLATES: protect on-track cells from score-based eviction -- the
            # whole point (a half-built exponential engine scores LOW but must
            # SURVIVE to completion). Sort protected (assembly >= _TPL_PROTECT)
            # LAST so they are pruned only if nothing else is left. tprogress is
            # 0 outside --templates, so eviction is unchanged in other modes.
            ranked = sorted(archive.items(),
                            key=lambda kv: (kv[1].tprogress >= _TPL_PROTECT,
                                            kv[1].promise(scale)))
            for k, _ in ranked[:len(archive) - archive_cap]:
                del archive[k]

        if log and it % 300 == 0:
            tp = (f" tprog={best['peak_tprogress']:.2f}" if templates else "")
            log(f"  [{seed}] it={it} cells={len(archive)} "
                f"best_ante={best['ante']} won={best['won']} "
                f"best_score={best['score']:.3g} hot={hot_seen[0]}{tp} "
                f"steps={steps_done} [{time.time()-t0:.0f}s]", flush=True)

    # Reporting fallback: if the peak score / a win came from the baseline
    # seeding (never re-improved in the loop), recover the engine from the
    # archive -- the cell key carries the held-joker signature at index 6.
    if archive:
        if not best["jokers"]:
            pk = max(archive, key=lambda k: archive[k].best_score)
            best["jokers"] = pk[6]
        if best["won"] and not best["win_jokers"]:
            wk = [k for k, e in archive.items() if e.won]
            if wk:
                best["win_jokers"] = max(wk, key=lambda k: archive[k].ante)[6]
        # PROOF: the MOST-ASSEMBLED engine (highest template fraction) and which
        # template it built -- reported even when it wasn't the top scorer, so we
        # can see whether the plan actually CONSTRUCTED a real exponential setup.
        if templates:
            ak = max(archive, key=lambda k: archive[k].tprogress)
            ae = archive[ak]
            best["assembled_jokers"] = ak[6]
            best["assembled_template"] = ae.tname
            best["assembled_enh"] = ak[7]  # Steel+Glass deck count bucket
            if best["template"] is None:
                best["template"] = ae.tname
    best.update(iters=it, steps=steps_done, cells=len(archive),
                elapsed=time.time() - t0, hot=hot_seen[0],
                peak_tprogress=max(best.get("peak_tprogress", 0.0),
                                   max((e.tprogress for e in archive.values()),
                                       default=0.0)))
    if return_archive:
        return base, best, archive
    return base, best


def best_entry(archive):
    """The single most-promising archived state: won first, then deepest ante,
    then strongest engine. Its `.trajectory` is the discovered best line of
    play from game start."""
    return max(archive.values(),
              key=lambda e: (int(e.won), e.ante, e.best_score))


# ---------------------------------------------------------------------------
# Worker entry points (module-level for multiprocessing pickling)
# ---------------------------------------------------------------------------

def _seed_str(prefix, i, pad):
    return f"{prefix}{i:0{pad}d}"


_CAT_NAMES = None


def _sig_names(sig) -> str:
    """Human-readable '+'-joined joker names for a joker_sig (catalog ids),
    tagged by power role: X=xmult, R=retrigger, C=copier. Used ONLY for
    reporting which synergy an engine used -- not part of any decision."""
    global _CAT_NAMES
    if not sig:
        return "-"
    if _CAT_NAMES is None:
        _CAT_NAMES = be.catalog_names()
    ids = _power_ids()
    out = []
    for j in sig:
        nm = _CAT_NAMES[j] if 0 <= j < len(_CAT_NAMES) else f"id{j}"
        tag = ("X" if j in ids["xmult"] else
               "R" if j in ids["retrig"] else
               "C" if j in ids["copier"] else "")
        out.append(nm + (f"[{tag}]" if tag else ""))
    return "+".join(out)


def _work_both(args):
    (i, prefix, pad, cfg, ckpt, tries, iterations, K, epsilon, time_cap,
     strong, scale, hints, templates, commit) = args
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    seed = _seed_str(prefix, i, pad)
    try:
        base, gx = explore_seed(seed, cfg, ckpt, dev, iterations, K, epsilon,
                                time_cap, tries=tries, log=print, strong=strong,
                                scale=scale, hints=hints, templates=templates,
                                commit=commit)
        return (seed, base, gx, None)
    except Exception:
        return (seed, None, None, traceback.format_exc())


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="SOLVE")
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=20)
    ap.add_argument("--seeds", default="",
                    help="explicit comma-list of seed indices (overrides "
                         "start/end); lets BEFORE/AFTER run the same hard set")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--unlock", default="fresh")
    ap.add_argument("--ckpt", default="training/priors/run9_gold_latest.pt")
    ap.add_argument("--tries", type=int, default=20, help="baseline rollouts/seed")
    ap.add_argument("--iterations", type=int, default=3000, help="explore rounds/seed")
    ap.add_argument("--K", type=int, default=25, help="steps per explore round")
    ap.add_argument("--epsilon", type=float, default=0.25, help="uniform-random kick")
    ap.add_argument("--time-cap", type=float, default=240.0, help="sec/seed for explore")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default="scratchpad/go_explore.csv")
    ap.add_argument("--strong", action="store_true",
                    help="v3 strengthened build-space exploration (systematic "
                         "shop/pack enumeration + reroll-fishing + cross-ante "
                         "backtracking). Off = v2 baseline.")
    ap.add_argument("--scale", action="store_true",
                    help="exponential-scaling-seeking discovery (implies strong): "
                         "score-dominant cell selection + multiplicative-jump "
                         "detection/riding + hard synergy-fishing from the top-"
                         "score frontier. For deep Gold walls needing 1e6+ hands.")
    ap.add_argument("--hints", action="store_true",
                    help="expert-guided EXPLORATION: bias acquire/reroll toward "
                         "the known power pieces (×mult / retrigger / copier "
                         "jokers, Steel/Glass cards, power editions, piece-minting "
                         "tarots) and bias return-visits toward engine-assembling "
                         "cells. Composes with --strong/--scale. Guidance only -- "
                         "the reward/objective stays outcome-only (win/score/depth).")
    ap.add_argument("--templates", action="store_true",
                    help="multi-round TEMPLATE PLANNING (implies strong levers): "
                         "PLAN toward a known exponential-engine template (Steel/"
                         "Baron, Glass cannon, retrigger stack, flush, planet+"
                         "copier, generic copier+×mult), PERSIST cells that are "
                         "on-track (protect high-assembly cells from score-based "
                         "eviction; return to them preferentially), and at levers "
                         "acquire the missing core/copier, use the deck-conversion "
                         "tarot, and POSITION the copier onto the ×mult joker. "
                         "Composes with --hints/--scale. Reward stays OUTCOME-ONLY "
                         "(win/score/depth) -- templates guide exploration + cell "
                         "retention only, never the objective.")
    ap.add_argument("--commit", default="",
                    help="commit ALL seeds to one named template (steel_baron / "
                         "glass_cannon / retrigger_photo / flush_pot / "
                         "planet_copier / xmult_copier). Implies --templates. The "
                         "seed then PURSUES that plan's full setup across rounds "
                         "(incl. deck conversion) instead of the greedy best-match "
                         "collapsing onto the easiest lone-×mult+copier build.")
    ap.add_argument("--commit-cycle", action="store_true",
                    help="commit each seed to a template ROUND-ROBIN across the "
                         "library (seed i -> template i %% n), so all templates get "
                         "tested across the seed set. Implies --templates.")
    ap.add_argument("--sanity", action="store_true",
                    help="just verify clone/restore round-trips, then exit")
    a = ap.parse_args()
    if a.commit or a.commit_cycle:
        a.templates = True

    cfg = {"unlock_mode": a.unlock, "stake": a.stake}

    if a.sanity:
        _sanity_check(cfg)
        return

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    seed_idxs = ([int(x) for x in a.seeds.split(",") if x.strip() != ""]
                 if a.seeds.strip() else list(range(a.start, a.end)))
    tnames = _template_names() if (a.commit_cycle or a.commit) else []

    def _commit_for(i):
        if a.commit:
            return a.commit
        if a.commit_cycle and tnames:
            return tnames[i % len(tnames)]
        return None

    jobs = [(i, a.prefix, a.pad, cfg, a.ckpt, a.tries, a.iterations,
             a.K, a.epsilon, a.time_cap, a.strong, a.scale, a.hints, a.templates,
             _commit_for(i))
            for i in seed_idxs]
    _mode = "SCALE" if a.scale else ("STRONG(v3)" if a.strong else "v2")
    if a.hints:
        _mode += "+HINTS"
    if a.templates:
        _mode += "+TEMPLATES"
    if a.commit:
        _mode += f"(commit={a.commit})"
    elif a.commit_cycle:
        _mode += "(commit=cycle)"
    print(f"mode={_mode} seeds={a.start}..{a.end} "
          f"stake={a.stake} tries={a.tries} iters={a.iterations} K={a.K} "
          f"time_cap={a.time_cap}s workers={a.workers}", flush=True)

    import multiprocessing as mp
    results = []
    t0 = time.time()
    with mp.Pool(processes=min(a.workers, len(jobs))) as pool:
        for res in pool.imap_unordered(_work_both, jobs):
            results.append(res)
            seed, base, gx, err = res
            if err:
                print(f"{seed}: ERROR\n{err}", flush=True)
            else:
                print(f"DONE {seed}: pol_b1={base['best_of_1']} "
                      f"pol_b{a.tries}={base['best_ante']} "
                      f"pol_mean={base['mean_ante']:.1f} pol_won={base['won']} "
                      f"| gx_ante={gx['ante']} gx_won={gx['won']} "
                      f"gx_score={gx['score']:.3g} hot={gx.get('hot',0)} "
                      f"seeded={gx['seeded_cells']} "
                      f"cells={gx['cells']} steps={gx['steps']} "
                      f"({gx['steps']/max(gx['elapsed'],1e-9):.0f} st/s)",
                      flush=True)
                # PROOF: which engine reached the peak score / won (report only).
                print(f"     [{seed}] peak_engine: {_sig_names(gx.get('jokers', ()))}"
                      + (f"  |  WIN_engine: {_sig_names(gx['win_jokers'])}"
                         if gx.get('win_jokers') else ""), flush=True)
                if a.templates:
                    print(f"     [{seed}] ASSEMBLED[{gx.get('assembled_template')}"
                          f" frac={gx.get('peak_tprogress', 0.0):.2f}"
                          f" deck_xmult_cards={gx.get('assembled_enh', 0)}]: "
                          f"{_sig_names(gx.get('assembled_jokers', ()))}", flush=True)

    results = [r for r in results if r[1] is not None]
    results.sort(key=lambda r: r[0])

    # ---- head-to-head table ----
    lines = ["seed,pol_b1_ante,pol_b20_ante,pol_mean_ante,pol_won,"
             "gx_ante,gx_won,gx_best_score,gx_deeper_than_b20,gx_hot_jumps,"
             "gx_reached_1e6,gx_template,gx_peak_tprogress,gx_peak_engine"]
    n_deeper = n_gx_wins = n_pol_wins = n_1e6 = 0
    n_deeper_b1 = 0
    scores = []
    sum_b1 = sum_b20 = sum_gx = 0.0
    for seed, base, gx, _ in results:
        deeper = gx["ante"] > base["best_ante"]
        reached = gx["score"] >= 1e6
        n_deeper += int(deeper)
        n_deeper_b1 += int(gx["ante"] > base["best_of_1"])
        n_gx_wins += int(gx["won"])
        n_pol_wins += int(base["won"])
        n_1e6 += int(reached)
        scores.append(gx["score"])
        sum_b1 += base["best_of_1"]; sum_b20 += base["best_ante"]; sum_gx += gx["ante"]
        eng = _sig_names(gx.get("jokers", ())).replace(",", ";")
        lines.append(f"{seed},{base['best_of_1']},{base['best_ante']},"
                     f"{base['mean_ante']:.2f},{int(base['won'])},"
                     f"{gx['ante']},{int(gx['won'])},{gx['score']:.4g},{int(deeper)},"
                     f"{gx.get('hot', 0)},{int(reached)},{gx.get('template')},"
                     f"{gx.get('peak_tprogress', 0.0):.2f},{eng}")
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")

    n = max(len(results), 1)
    scores_sorted = sorted(scores)
    med = scores_sorted[len(scores_sorted) // 2] if scores_sorted else 0.0
    mx = max(scores) if scores else 0.0
    print("\n=== HEAD-TO-HEAD (Gold stake) ===", flush=True)
    print("\n".join(lines), flush=True)
    print(f"\nseeds={len(results)}  "
          f"mean_ante: pol_b1={sum_b1/n:.2f} pol_b20={sum_b20/n:.2f} "
          f"gx={sum_gx/n:.2f}", flush=True)
    print(f"gx_best_score: median={med:.3g} max={mx:.3g}  "
          f"seeds_reaching_1e6={n_1e6}/{len(results)}", flush=True)
    if a.templates:
        tps = sorted(gx.get("peak_tprogress", 0.0) for _, _, gx, _ in results)
        med_tp = tps[len(tps) // 2] if tps else 0.0
        n_full = sum(1 for x in tps if x >= 0.999)
        n_half = sum(1 for x in tps if x >= 0.5)
        from collections import Counter
        tcnt = Counter(gx.get("template") for _, _, gx, _ in results)
        print(f"template_assembly: median_peak={med_tp:.2f} "
              f"seeds_fully_assembled={n_full}/{len(results)} "
              f"seeds>=0.5={n_half}/{len(results)}", flush=True)
        print(f"template_of_peak_engine: "
              + " ".join(f"{k}={v}" for k, v in tcnt.most_common()), flush=True)
    print(f"gx_deeper_than_b20={n_deeper}  gx_deeper_than_b1={n_deeper_b1}  "
          f"gx_wins={n_gx_wins}  policy_b20_wins={n_pol_wins}  "
          f"total_time={time.time()-t0:.0f}s", flush=True)
    print(f"wrote {a.out}", flush=True)


def _sanity_check(cfg):
    """10-line clone/restore round-trip verification."""
    env = be.BalatroEnv(cfg)
    env.reset("SOLVE0000")
    # advance a few steps
    for _ in range(5):
        legal = env.legal_actions()
        if not legal or env.done:
            break
        env.step(legal[0])
    snap = env.clone_state()
    obs_a = env.obs()
    info_a = env.info()
    # step forward, then restore
    legal = env.legal_actions()
    if legal:
        env.step(legal[0])
    env.restore_state(snap)
    obs_b = env.obs()
    info_b = env.info()
    ok = all(np.array_equal(np.asarray(obs_a[k]), np.asarray(obs_b[k]))
             for k in obs_a)
    ok = ok and info_a == info_b
    print(f"clone/restore round-trip OK={ok}")
    print(f"  ante={info_b.get('ante')} state={info_b.get('state')} "
          f"dollars={info_b.get('dollars')}")
    if not ok:
        for k in obs_a:
            if not np.array_equal(np.asarray(obs_a[k]), np.asarray(obs_b[k])):
                print(f"  MISMATCH obs[{k}]")
        raise SystemExit("round-trip FAILED")


if __name__ == "__main__":
    main()
