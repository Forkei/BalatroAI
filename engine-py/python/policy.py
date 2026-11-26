"""Entity-token transformer policy for BalatroAI (v2).

Implements docs/research/03-rl-design.md §7 over the factored obs/mask dicts
exported natively by balatro_env (docs/ENV_SPEC.md). One shared transformer
encoder over per-area entity tokens; factored action heads whose composite
log-prob is the sum of the chosen components:

  tokens:  hand(16) | jokers(10) | consumables(4) | shop(9) | pack(5) | global(1)
           (obs_r5 = env revision 5: hand(32) | jokers(16) | consumables(8) | shop(15) |
           pack(5) | global(1); the rows past the old capacities come from the env's `x5`
           arrays and are merged by `BalatroPolicy._merge_r5`)
  heads:   action-type(17, or 19 with obs_r5 = env revision 5: reroll_boss, reach; masked;
             rearrange unmodelled)
           play/discard subset (637 static <=5-of-10 subsets of the hand
             WINDOW = the first 10 hand slots, the original 218 <=5-of-8 rows
             first; scored by summing selected-card embeddings through a small
             MLP; masked exactly like the v1 flat wrapper incl. forced cards +
             select_bounds). Hand cards past the window are visible tokens but
             cannot be played / discarded (Cerulean Bell's forced card is
             brought inside the window by the env)
           pointer heads (dot-product attention from the trunk over entity
             tokens): sell_joker, sell_consumable, use_consumable, buy(9),
             buy_and_use(6), open_pack(2), pick_pack(5)
           hand-target head (autoregressive pointer over hand slots + STOP)
             for targeted consumables / targeted pack tarots (Aura's
             edition-free constraint and The Death's ordered pair included)
           value head

Action struct (numpy int64, -1 = unused):
  a_type (B,)  a_sub (B,)  a_ptr (B,)  a_tgt (B, MAX_TGT)  a_ntgt (B,)
  valid (B,)   -- 0 marks fallback steps (no modelled action was legal);
                  the trainer must execute an env-chosen legal action and
                  exclude the row from the policy loss.

The same module is reused by the MCTS build (ARCH.md).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

import balatro_env as be

SPEC = be.env_spec()

# --------------------------------------------------------------------------
# Static layout (mirrors engine-py/src/spec.rs; that file is a frozen
# contract -- "everything here is STATIC").
# --------------------------------------------------------------------------

MAX_HAND = SPEC["MAX_HAND"]          # 16
MAX_JOKERS = SPEC["MAX_JOKERS"]      # 10
MAX_CONS = SPEC["MAX_CONS"]          # 4
N_SHOP = SPEC["N_SHOP"]              # 9 (6 cards, voucher, 2 packs)
MAX_SHOP_CARDS = SPEC["MAX_SHOP_CARDS"]  # 6
SHOP_PACK_ROW0 = SPEC["SHOP_PACK_ROW0"]  # 7
SHOP_VOUCHER_ROW = SPEC["SHOP_VOUCHER_ROW"]  # 6
N_PACKS = SPEC["N_PACKS"]            # 2
MAX_PACK = SPEC["MAX_PACK"]          # 5
MAX_DECK_MODS = SPEC["MAX_DECK_MODS"]  # 40 (obs v2 H1: modified-deck-card tokens)
F_CARD = SPEC["F_CARD"]              # 26
F_JOKER = SPEC["F_JOKER"]            # 15
F_CONS = SPEC["F_CONS"]              # 9 (obs v3: 3 base + 6-wide F_CE effect block)
F_SHOP = SPEC["F_SHOP"]              # 14 (obs v3: 8 base + 6-wide F_CE effect block)
F_CE = SPEC["F_CE"]                  # 6 (consumable-effect block; also pack_effect)
GLOBAL_LEN = SPEC["GLOBAL_LEN"]      # 359 (344 v1/v2 + 15-slot deck one-hot)
N_TYPES = SPEC["N_ACTION_TYPES"]     # 19 (17 before env revision 5: reroll_boss, reach)
CATALOG = SPEC["CATALOG_SIZE"]       # 276 (+1 padding id 0)
N_BLINDS = SPEC["N_BLINDS"]

# Card feature columns (spec.rs).
C_ENH, C_ED, C_SEAL, C_PRESENT, C_DEBUFF, C_FACE_DOWN = 17, 18, 19, 20, 21, 22
C_RANK, C_SUIT = 0, 13               # rank one-hot 13, suit one-hot 4


def _v4_widths() -> dict:
    """Last-dim widths of the obs-v4 extra fields; read from the env's PACKED
    layout when it exports them (engine-py/README.md), else the v4.0 spec."""
    w = {"sub_play": 12, "g_pv": 24, "shop_x": 4, "pack_x": 4, "jokers_x": 8, "g_x": 40}
    layout = (SPEC.get("PACKED") or {}).get("obs_f", {})
    for k in w:
        if k in layout:
            w[k] = int(layout[k]["shape"][-1])
    return w


SPEC_V4 = _v4_widths()

# Env revision 5 (the development log section 21): two appended float arrays. Widths and row
# offsets come from the env; they are constants there and may change.
HAS_R5 = "G_R5_LEN" in SPEC
if HAS_R5:
    G_R5_LEN = int(SPEC["G_R5_LEN"])
    R5T_ROWS = int(SPEC["R5T_ROWS"])
    R5 = dict(SPEC["R5"])
    R5T_SHOP0 = int(R5["TOK_SHOP0"])
    R5T_DECK_X0 = int(R5["TOK_DECK_X0"])
# Env revision 5, reach and capacity: rows past the old capacities live in `x5` arrays.
HAS_X5 = "X5" in SPEC
if HAS_X5:
    X5 = dict(SPEC["X5"])
# Build goals (docs/BUILD_GOALS.md): the `g_build` obs field (one-hot of the episode's hand-type
# goal, zero = none) and the `play_sub_mask` mask field (which window subsets a play may be).
BUILD_GOALS = list(SPEC.get("BUILD_GOALS") or ["none"])
G_BUILD_LEN = int(SPEC.get("G_BUILD_LEN") or 12)
TYPE_SKIP_HIDDEN = 64    # width of the optional type skip connection (docs/TYPE_SKIP.md)
J_PRESENT, J_ED = 0, 3
CO_PRESENT = 0
S_PRESENT, S_ED = 0, 7

# Action types.
(A_SELECT, A_SKIP, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE_C, A_MOVE_J,
 A_BUY, A_BUY_USE, A_REROLL, A_OPEN_PACK, A_PICK_PACK, A_SKIP_PACK,
 A_CASH_OUT, A_END_SHOP, A_REARRANGE) = range(17)
A_REROLL_BOSS = 17                   # env revision 5 (obs_r5 nets only)
A_REACH = 18                         # env revision 5: bring a held card into the play window
N_TYPES_V4 = 17                      # the type head of every net built without obs_r5

# move_joker is now modelled (obs v3: engine exposes joker_move_mask +
# A_MOVE_JOKER legal with >=2 jokers). rearrange_hand stays deferred
# (research/03 §7: reorder is deferrable; engine auto-sorts the hand).
MODELED_TYPES = np.ones(max(N_TYPES, N_TYPES_V4), dtype=bool)
MODELED_TYPES[[A_REARRANGE]] = False

# The play / discard WINDOW: hand slots 0..HAND_WINDOW-1 (the engine sorts the
# hand high rank first, so the window holds the highest cards; cards past it are
# visible but unaddressable). Static subset table, NESTED: the original 218
# <=5-of-8 rows first and in their original order (lexicographic per size), then
# the rows that contain slot 8 (163), then those that contain slot 9 (256): 637
# rows for a 10-slot window. Identical to engine `preview::SUBSETS` /
# `balatro_env.subsets_table()` (tests/test_subsets.py).
HAND_WINDOW = SPEC["HAND_WINDOW"]    # 10
BASE_WINDOW = SPEC["BASE_WINDOW"]    # 8: hands of <= 8 cards see the original layout


def _build_subsets() -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for size in range(1, 6):
        out.extend(itertools.combinations(range(BASE_WINDOW), size))
    for w in range(BASE_WINDOW + 1, HAND_WINDOW + 1):
        for size in range(1, 6):
            out.extend(c for c in itertools.combinations(range(w), size) if c[-1] == w - 1)
    return out


SUBSETS: list[tuple[int, ...]] = _build_subsets()
N_SUB = len(SUBSETS)
N_SUB_BASE = SPEC["N_SUB_BASE"]  # 218
assert N_SUB == SPEC["PACKED"]["N_SUBSETS"] and N_SUB_BASE == 218

_SUB_NP = np.zeros((N_SUB, HAND_WINDOW), dtype=bool)
for _k, _s in enumerate(SUBSETS):
    _SUB_NP[_k, list(_s)] = True
_SUB_SIZES_NP = _SUB_NP.sum(axis=1).astype(np.int64)

# obs v4 (score preview) tables. Each subset as a HAND_WINDOW-bit slot mask; the
# "subset-max" closure over those masks gives, for any set of kept slots, the
# best previewed play that uses only kept cards.
_FULL_MASK = (1 << HAND_WINDOW) - 1
_SUB_BITS_NP = (_SUB_NP.astype(np.int64) * (1 << np.arange(HAND_WINDOW, dtype=np.int64))).sum(axis=1)
_KEPT_IDX_NP = _FULL_MASK ^ _SUB_BITS_NP                            # slots left after discarding subset k
_DROP_BIT_NP = np.stack([np.arange(_FULL_MASK + 1, dtype=np.int64) & ~(1 << b)
                         for b in range(HAND_WINDOW)])              # (W, 2^W)
_EXCL_IDX_NP = _FULL_MASK ^ (1 << np.arange(HAND_WINDOW, dtype=np.int64))  # all slots but c

# sub_play raw columns (engine-py/README.md, obs v4)
(SP_OK, SP_TYPE, SP_LSCORE, SP_LCHIPS, SP_LMULT, SP_DOLLARS, SP_NSCORING,
 SP_NPLAYED, SP_CLEARS, SP_REJECTED, SP_LUCK, SP_OX) = range(12)
GPV_VALID, GPV_BEST, GPV_BEST_TYPE, GPV_LREM, GPV_LPACE = 0, 1, 2, 3, 4
N_HAND_TYPES = 12
F_PP = 1 + N_HAND_TYPES + 3 + 1 + 3 + 4 + 2      # 26 derived per-play-subset features
F_PD = 6                                          # derived per-discard-subset features
F_HPV = 4                                         # derived per-hand-card features
PP_DELTA_BEST = 1 + N_HAND_TYPES + 3              # column of delta_best in f_p
PD_KEPT_DELTA = 2                                 # column of kept_delta in f_d

# --------------------------------------------------------------------------
# Hand-target bounds for targeted consumables (mirrors
# engine/src/consumables.rs highlight_limits + core.rs consumable_usable).
# Needed Python-side because pack picks don't export target bounds.
# table[catalog_id] = (lo, hi); AURA_ID needs an edition-free, face-up target;
# DEATH_ID is an ordered pair (click order matters).
# --------------------------------------------------------------------------

MAX_TGT = 3  # max targets any consumable takes (star/moon/sun/world = 3)


def _build_target_table() -> tuple[np.ndarray, int, int]:
    keys = be.catalog_keys()
    lo_hi = {
        **{k: (1, 2) for k in ("c_magician", "c_empress", "c_heirophant",
                               "c_strength", "c_hanged_man")},
        "c_death": (2, 2),
        **{k: (1, 1) for k in ("c_lovers", "c_chariot", "c_justice",
                               "c_devil", "c_tower", "c_talisman",
                               "c_deja_vu", "c_trance", "c_medium",
                               "c_cryptid", "c_aura")},
        **{k: (1, 3) for k in ("c_star", "c_moon", "c_sun", "c_world")},
    }
    # catalog_keys() includes the padding entry at index 0, so the catalog
    # id IS the index into the list (be.catalog_id(keys[i]) == i).
    tab = np.zeros((CATALOG + 1, 2), dtype=np.int64)
    aura_id = death_id = 0
    for cid, k in enumerate(keys):
        if k in lo_hi:
            tab[cid] = lo_hi[k]
        if k == "c_aura":
            aura_id = cid
        if k == "c_death":
            death_id = cid
    assert aura_id == be.catalog_id("c_aura")
    assert death_id == be.catalog_id("c_death")
    return tab, aura_id, death_id


TGT_TABLE_NP, AURA_ID, DEATH_ID = _build_target_table()

NEG_INF = -1e9

class Layout:
    """Token layout of a net: how many rows each entity group has and where the group
    starts. `Layout(False)` is the layout of revisions 3 and 4 (hand 16, jokers 10,
    consumables 4, shop 9); `Layout(True)` the capacity of env revision 5 (hand 32,
    jokers 16, consumables 8, shop 9 + the Voucher-Tag vouchers past the two old rows).
    The groups stay contiguous in both, in the same order, so a net of either layout is
    the same function of the same present tokens (the absent ones are masked)."""

    def __init__(self, r5: bool):
        x = X5 if (r5 and HAS_X5) else {"HAND_X5": 0, "JOK_X5": 0, "CONS_X5": 0, "VOUCH_X5": 0}
        self.r5 = bool(r5)
        self.n_hand = MAX_HAND + x["HAND_X5"]
        self.n_jok = MAX_JOKERS + x["JOK_X5"]
        self.n_cons = MAX_CONS + x["CONS_X5"]
        self.n_shop = N_SHOP + x["VOUCH_X5"]
        self.t_hand = 0
        self.t_joker = self.t_hand + self.n_hand
        self.t_cons = self.t_joker + self.n_jok
        self.t_shop = self.t_cons + self.n_cons
        self.t_pack = self.t_shop + self.n_shop
        self.t_glob = self.t_pack + MAX_PACK
        self.n_tokens = self.t_glob + 1
        # (first entity-token id, width) of each pointer head's key window, head order H_*.
        self.ptr_windows = [(self.t_joker, self.n_jok), (self.t_cons, self.n_cons),
                            (self.t_cons, self.n_cons), (self.t_shop, self.n_shop),
                            (self.t_shop, MAX_SHOP_CARDS),
                            (self.t_shop + SHOP_PACK_ROW0, N_PACKS), (self.t_pack, MAX_PACK),
                            (self.t_joker, self.n_jok)]
        self.ptr_w = max(w for _, w in self.ptr_windows)   # widest pointer head
        self.k_buckets = ((16, 24, 32, 45, 64, self.n_tokens) if r5 else (16, 24, 32, self.n_tokens))


BASE_LAYOUT = Layout(False)
R5_LAYOUT = Layout(True) if HAS_X5 else BASE_LAYOUT

# token slot offsets of the base layout (revisions 3 and 4)
T_HAND = BASE_LAYOUT.t_hand
T_JOKER = BASE_LAYOUT.t_joker        # 16
T_CONS = BASE_LAYOUT.t_cons          # 26
T_SHOP = BASE_LAYOUT.t_shop          # 30
T_PACK = BASE_LAYOUT.t_pack          # 39
T_GLOBAL = BASE_LAYOUT.t_glob        # 44
N_TOKENS = BASE_LAYOUT.n_tokens      # 45
N_TOKENS_R5 = R5_LAYOUT.n_tokens     # 77


# Pointer-style second-stage heads, in the order they are stacked by the static
# path. PTR_HEAD[a_type] -> row in that stack (-1: the action type has no
# pointer head). move_joker's first step (`from`) is the 8th head.
PTR_W = MAX_JOKERS                   # widest pointer head (jokers) = 10
(H_SELL_J, H_SELL_C, H_USE_C, H_BUY, H_BUY_USE, H_OPEN, H_PICK, H_MOVE) = range(8)
_PTR_HEAD_NP = np.full(max(N_TYPES, N_TYPES_V4), -1, dtype=np.int64)
_PTR_HEAD_NP[[A_SELL_J, A_SELL_C, A_USE_C, A_BUY, A_BUY_USE, A_OPEN_PACK,
              A_PICK_PACK, A_MOVE_J]] = [H_SELL_J, H_SELL_C, H_USE_C, H_BUY,
                                         H_BUY_USE, H_OPEN, H_PICK, H_MOVE]
# Padding logit for widths shorter than the stage-2 width: strictly BELOW the
# NEG_INF mask value so an (impossible in practice) all-illegal row still
# resolves inside its real entries exactly like the per-head legacy code did.
NEG_PAD = 2.0 * NEG_INF

# (first entity-token id, width) of each pointer head's key window, head order H_*.
PTR_WINDOWS = BASE_LAYOUT.ptr_windows


def _build_ptr_tables(layout: Layout = BASE_LAYOUT):
    """Static gather tables for the fused pointer block. Per pointer head h
    (order H_*): the widest-head-wide window of entity-token ids its keys come from
    (10 in the base layout, 16 at revision 5), the positions of its legality mask
    inside the concatenated mask vector (the last column is an always-False padding
    column), and the additive pad bias that sends window padding to NEG_PAD
    (= NEG_INF + NEG_INF) while real-but-illegal entries stay at NEG_INF."""
    widths = [w for _, w in layout.ptr_windows]
    offs = np.concatenate([[0], np.cumsum(widths)])
    total = int(offs[-1])
    idx = np.full((8, layout.ptr_w), total, dtype=np.int64)   # `total` = always-False/zero pad column
    padb = np.full((8, layout.ptr_w), NEG_INF, dtype=np.float32)
    for h, ((t0, w), o) in enumerate(zip(layout.ptr_windows, offs[:-1])):
        idx[h, :w] = np.arange(o, o + w)
        padb[h, :w] = 0.0
    return torch.from_numpy(idx), torch.from_numpy(padb)


# Packed int output of act(): one (B, IP_COLS) int64 tensor -> a single
# device->host transfer for the trainer.
IP_TYPE, IP_SUB, IP_PTR, IP_NTGT, IP_VALID = 0, 1, 2, 3, 4
IP_TGT = 5                           # IP_TGT .. IP_TGT+MAX_TGT-1
IP_NTOK = IP_TGT + MAX_TGT           # present entity tokens of the row (incl. global)
IP_COLS = IP_NTOK + 1

# Token-count buckets for the compacted encoder (k_tokens=). A row has on
# average ~7 present tokens of N_TOKENS=45 (hand/joker/shop/pack slots are
# mostly empty), so running the transformer on only the present tokens is
# exact (absent tokens are masked as keys and never read by any head) and
# much cheaper. K must be >= max present count over the batch.
K_BUCKETS = (16, 24, 32, N_TOKENS)
# Packed float output: (B, 3) = logp, entropy, value.
FP_LOGP, FP_ENT, FP_VALUE = 0, 1, 2


def _masked_categorical(logits: torch.Tensor, mask: torch.Tensor):
    """Return logits with illegal entries at NEG_INF (mask: bool, True=legal)."""
    return logits.masked_fill(~mask, NEG_INF)


def _sample(logits: torch.Tensor, greedy: bool) -> torch.Tensor:
    if greedy:
        return logits.argmax(-1)
    return torch.distributions.Categorical(logits=logits).sample()


def _sample_static(logits: torch.Tensor, greedy: bool) -> torch.Tensor:
    """Sync-free categorical sample: Gumbel-max / exponential race, which is an
    EXACT sample from softmax(logits) (the same trick torch.multinomial uses).
    Uses only elementwise ops + the default CUDA generator, so it is safe to
    capture in a CUDA graph (the philox offset advances on every replay)."""
    if greedy:
        return logits.argmax(-1)
    e = torch.empty_like(logits).exponential_().clamp_(min=1e-30)
    return (logits - e.log()).argmax(-1)


def _logp_ent_static(logits: torch.Tensor, choice: torch.Tensor):
    """Same values as _logp_ent with fewer kernel launches: the clamp in the
    reference is a no-op (masked entries are finite, ~-1e9, with p == 0), and
    sum(p*logp) is one fused batched dot."""
    lsm = F.log_softmax(logits, -1)
    ent = -torch.einsum("bn,bn->b", lsm.exp(), lsm)
    return lsm.gather(-1, choice.unsqueeze(-1)).squeeze(-1), ent


def _logp_ent(logits: torch.Tensor, choice: torch.Tensor):
    logp_all = F.log_softmax(logits, -1)
    p = logp_all.exp()
    ent = -(p * logp_all.clamp(min=NEG_INF)).sum(-1)
    return logp_all.gather(-1, choice.unsqueeze(-1)).squeeze(-1), ent


class Pointer(nn.Module):
    """Dot-product pointer: trunk query over a slice of entity tokens."""

    def __init__(self, d_trunk: int, d_model: int, d_k: int = 64):
        super().__init__()
        self.q = nn.Linear(d_trunk, d_k)
        self.k = nn.Linear(d_model, d_k)
        self.scale = 1.0 / math.sqrt(d_k)

    def forward(self, trunk: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
        q = self.q(trunk).unsqueeze(-1)          # (B, dk, 1)
        k = self.k(toks)                          # (B, n, dk)
        return (k @ q).squeeze(-1) * self.scale   # (B, n)


class BalatroPolicy(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6,
                 d_ff: int = 768, d_trunk: int = 1024, d_k: int = 64,
                 obs_v4: bool = False, pv_prior: float = 0.0,
                 pv_prior_discard: float = 0.0, desc: dict | None = None,
                 obs_r5: bool = False, build_goals: bool = False, type_skip: bool = False):
        """obs_v4: consume the observation-v4 extras (score preview `sub_play`
        / `g_pv`, stickers `shop_x` / `pack_x`, hidden joker state `jokers_x`,
        game extras `g_x`). Every v4 branch is ADDITIVE and zero-initialised, so
        a v4 net with v3 weights loaded computes exactly the v3 function (v3
        checkpoints warm-start with strict=False) and the v3 parameters /
        state_dict keys are unchanged.
        pv_prior: initial weight of the preview skip connection on the
        "log-score below the best play" feature of PLAY subsets (0 = learn it
        from scratch; 32 = 2 logits per halving of score). An initialisation,
        not a reward. Measured on run6c with no training (SOLVE-1000, paired):
        64 -> +2.2 +/- 1.7 points of win rate; 512 (about "always play the best
        previewed hand") -> +3.8 +/- 2.1.
        pv_prior_discard: same for DISCARD subsets, on "best play still
        available from the kept cards". Default 0: at 256 it cost about 2 points
        in the same test (the net's own discards beat "never break up the
        current best hand").
        desc: semantic descriptor tables (docs/DESCRIPTORS.md) as
        {"catalog": [CATALOG + 1, D], "blind": [N_BLINDS + 1, Db]} arrays /
        tensors: what every joker, consumable, voucher, pack and boss DOES, as
        measured on the engine. A small MLP turns each row into a vector that
        is added to the token of every entity carrying that id (jokers,
        consumables, shop rows, pack cards, the open pack and the blinds in the
        global token). Additive and zero-initialised like the v4 branches; the
        tables are persistent buffers, so a checkpoint keeps the tables it was
        trained with. None = the net knows items only by learned id embedding.
        obs_r5: consume the env-revision-5 fields (`g_r5`, `tok_r5`, the To Do
        column of `shop_x` / `pack_x`, the longer modified-card list) and the
        18th action type (reroll_boss). Needs obs_v4. Additive and zero-initialised
        like the v4 branches; the type head grows by one zero row, so a revision-4
        checkpoint loads through `load_r4_checkpoint` and computes the same
        function on observations whose revision-5 columns are zero and whose new
        action is masked. A net built without obs_r5 has the 17-wide type head
        it always had and ignores the new arrays and the 18th mask entry.
        build_goals: read the episode's build goal (`g_build`, docs/BUILD_GOALS.md) through a
        zero-initialised linear map without bias added to the global token. The goal none is the
        zero vector, so for it the branch adds exactly 0 whatever its weights; with the initial
        zero weights it adds 0 for every goal (a net loaded from a checkpoint without the branch
        computes that checkpoint's function). Every net, with or without the branch, honours the
        `play_sub_mask` of the masks when the env provides it.
        type_skip: a small MLP from the raw global observation vector (`global`, GLOBAL_LEN floats)
        to the action-type logits, Linear(GLOBAL_LEN, 64) -> ReLU -> Linear(64, n_types), whose
        output is ADDED to `type_head(trunk)` before the masking (docs/TYPE_SKIP.md). Its last layer
        is zero-initialised (weight and bias), so a net loaded from a checkpoint without the branch
        computes exactly that checkpoint's function. It gives the action-type decision a direct read
        of global facts (stake, ante, blind on deck, the skip tags) that the trunk does not carry
        there. Without the flag the module, its state_dict and every output are as before."""
        super().__init__()
        self.d_model = d_model
        self.obs_v4 = obs_v4
        self.obs_r5 = bool(obs_r5)
        if self.obs_r5:
            assert obs_v4, "obs_r5 builds on the obs-v4 branches"
            assert HAS_R5 and N_TYPES > A_REROLL_BOSS, (
                "this balatro_env build predates env revision 5 (no g_r5 / reroll_boss)")
        self.n_types = N_TYPES if self.obs_r5 else N_TYPES_V4
        self.build_goals = bool(build_goals)
        # token layout: the base one (revisions 3 / 4) or the revision-5 capacity
        self.L = R5_LAYOUT if self.obs_r5 else BASE_LAYOUT
        self.n_tokens = self.L.n_tokens
        self.k_buckets = self.L.k_buckets
        self.grad_checkpoint = False   # per-encoder-block activation checkpointing (training memory)
        # Row split of the subset head (see `_pv_split`): None = dense over all
        # N_SUB rows; an int E >= 0 = base rows for every sample + the extension
        # rows (those naming slots 8.. of the window) only for up to E gathered
        # samples that hold more than BASE_WINDOW cards. Set by the caller that
        # knows the batch (PackedActor / GraphActor / the updater) via
        # `with_ext(E)`; exact iff no more than E samples hold > 8 cards.
        self.ext_rows = None
        d = d_model

        # --- token builders -------------------------------------------------
        self.card_proj = nn.Linear(F_CARD, d)      # shared: hand + pack rows
        self.joker_proj = nn.Linear(F_JOKER, d)    # obs v3: F_JOKER 15 -> 16
        self.cons_proj = nn.Linear(F_CONS, d)      # obs v3: F_CONS 3 -> 9
        self.shop_proj = nn.Linear(F_SHOP, d)      # obs v3: F_SHOP 8 -> 14
        # obs v3: pack cards carry the F_CE effect block in the standalone
        # `pack_effect` array (row-aligned to `pack`/`pack_id`); ride it onto
        # each pack token the way the shop's F_CE block rides its shop features.
        self.pack_ce_proj = nn.Linear(F_CE, d)

        self.id_emb = nn.Embedding(CATALOG + 1, d, padding_idx=0)
        self.enh_emb = nn.Embedding(16, 16)
        self.ed_emb = nn.Embedding(8, 12)
        self.seal_emb = nn.Embedding(8, 12)
        self.card_aux_proj = nn.Linear(16 + 12 + 12, d)  # enh+ed+seal -> d
        self.joker_ed_proj = nn.Linear(12, d)
        self.shop_ed_proj = nn.Linear(12, d)

        self.pos_emb = nn.Embedding(self.L.n_tokens, d)   # token-slot identity
        self.tok_norm = nn.LayerNorm(d)

        # global vector -> global token
        self.blind_emb = nn.Embedding(N_BLINDS + 1, 32)
        self.voucher_emb = nn.Embedding(64, 16)
        # trailing "+ d + d": pack-catalog id emb + the H1 deck_mods pool.
        g_in = GLOBAL_LEN + SPEC["DECK_REMAINING"] + SPEC["DECK_AUX"] + 32 + 32 + 16 + d + d
        self.global_mlp = nn.Sequential(
            nn.Linear(g_in, 384), nn.GELU(), nn.Linear(384, d))

        # --- transformer ----------------------------------------------------
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d_ff, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.out_norm = nn.LayerNorm(d)

        # --- pooling + trunk ------------------------------------------------
        self.pool_q = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.pool_k = nn.Linear(d, d)
        self.trunk = nn.Sequential(
            nn.Linear(2 * d, d_trunk), nn.GELU(),
            nn.Linear(d_trunk, d_trunk), nn.GELU())

        # --- heads ----------------------------------------------------------
        self.type_head = nn.Linear(d_trunk, self.n_types)
        self.value_head = nn.Linear(d_trunk, 1)
        nn.init.orthogonal_(self.value_head.weight, 1.0)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.type_head.weight, 0.01)
        nn.init.zeros_(self.type_head.bias)

        # subset head: per-card embedding, sum over subset, tiny MLP, two
        # scorers (play / discard) + trunk-conditioned gate
        self.sub_card = nn.Linear(d, d_k)
        self.sub_mlp = nn.Sequential(nn.Linear(d_k, d_k), nn.GELU())
        self.sub_ctx = nn.Linear(d_trunk, d_k)  # conditions scores on state
        self.play_out = nn.Linear(d_k, 1)
        self.discard_out = nn.Linear(d_k, 1)

        self.ptr_sell_joker = Pointer(d_trunk, d, d_k)
        self.ptr_sell_cons = Pointer(d_trunk, d, d_k)
        self.ptr_use_cons = Pointer(d_trunk, d, d_k)
        self.ptr_buy = Pointer(d_trunk, d, d_k)
        self.ptr_buy_use = Pointer(d_trunk, d, d_k)
        self.ptr_open_pack = Pointer(d_trunk, d, d_k)
        self.ptr_pick_pack = Pointer(d_trunk, d, d_k)

        # move-joker head: two-step autoregressive pointer over joker tokens.
        # step 1 picks `from` (masked by joker_move); step 2 picks `to`
        # (joker_move & != from), its query conditioned on the chosen from-token.
        self.ptr_move_from = Pointer(d_trunk, d, d_k)
        self.ptr_move_to = Pointer(d_trunk, d, d_k)
        self.move_from_ctx = nn.Linear(d, d_trunk)  # from-token -> to-query ctx

        # autoregressive hand-target head
        self.tgt_ctx = nn.Linear(d_trunk, d)
        self.tgt_step_emb = nn.Embedding(MAX_TGT + 1, d)
        self.tgt_q = nn.Sequential(nn.GELU(), nn.Linear(d, d_k))
        self.tgt_k = nn.Linear(d, d_k)
        self.tgt_stop = nn.Parameter(torch.randn(d_k) / math.sqrt(d_k))
        self.tgt_scale = 1.0 / math.sqrt(d_k)

        def zlin(i, o, bias=True):
            m = nn.Linear(i, o, bias=bias)
            nn.init.zeros_(m.weight)
            if bias:
                nn.init.zeros_(m.bias)
            return m

        # --- descriptor branch ("reading"; additive, zero-init) ----------------
        self.has_desc = desc is not None
        if self.has_desc:
            cat = torch.as_tensor(desc["catalog"]).detach().clone().float()
            bl = torch.as_tensor(desc["blind"]).detach().clone().float()
            assert cat.shape[0] == CATALOG + 1, (cat.shape, CATALOG + 1)
            assert bl.shape[0] == N_BLINDS + 1, (bl.shape, N_BLINDS + 1)
            self.register_buffer("DESC_CAT", cat)
            self.register_buffer("DESC_BLIND", bl)
            # rows without any descriptor (padding id 0, items outside the
            # tables) must stay exactly zero after the MLP's biases
            self.register_buffer("DESC_CAT_NZ", (cat.abs().sum(1, keepdim=True) > 0).float(),
                                 persistent=False)
            self.register_buffer("DESC_BLIND_NZ", (bl.abs().sum(1, keepdim=True) > 0).float(),
                                 persistent=False)
            self.desc_cat = nn.Sequential(nn.Linear(cat.shape[1], 256), nn.GELU(), zlin(256, d))
            self.desc_blind = nn.Sequential(nn.Linear(bl.shape[1], 64), nn.GELU(), zlin(64, d))

        # --- obs v4 branches (additive, zero-init) -----------------------------
        if obs_v4:
            self.v4_hand = zlin(F_HPV, d)
            self.v4_jok = zlin(SPEC_V4["jokers_x"], d)
            self.v4_shop = zlin(SPEC_V4["shop_x"], d)
            self.v4_pack = zlin(SPEC_V4["pack_x"], d)
            g4 = SPEC_V4["g_pv"] + N_HAND_TYPES + 1 + SPEC_V4["g_x"]
            self.v4_glob = nn.Sequential(nn.Linear(g4, 192), nn.GELU(), zlin(192, d))
            self.pv_play = nn.Sequential(nn.Linear(F_PP, 64), nn.GELU(), zlin(64, d_k))
            self.pv_disc = nn.Sequential(nn.Linear(F_PD, 64), nn.GELU(), zlin(64, d_k))
            self.pv_play_skip = zlin(F_PP, 1, bias=False)
            self.pv_disc_skip = zlin(F_PD, 1, bias=False)
            with torch.no_grad():
                if pv_prior:
                    self.pv_play_skip.weight[0, PP_DELTA_BEST] = pv_prior
                if pv_prior_discard:
                    self.pv_disc_skip.weight[0, PD_KEPT_DELTA] = pv_prior_discard
            for name, arr in (("SUB_BITS", _SUB_BITS_NP), ("KEPT_IDX", _KEPT_IDX_NP),
                              ("DROP_BIT", _DROP_BIT_NP), ("EXCL_IDX", _EXCL_IDX_NP)):
                self.register_buffer(name, torch.from_numpy(arr), persistent=False)
            self.register_buffer(
                "SUB_K5", torch.from_numpy(_SUB_SIZES_NP.astype(np.float32) / 5.0),
                persistent=False)

        # --- env revision 5 branches (additive, zero-init) ---------------------
        if self.obs_r5:
            # the new action type starts at logit 0 weight / 0 bias (the type head's
            # other rows keep their init); `load_r4_checkpoint` pads a 17-row head.
            with torch.no_grad():
                self.type_head.weight[A_REROLL_BOSS].zero_()
                self.type_head.bias[A_REROLL_BOSS] = 0.0
            self.r5_glob = nn.Sequential(nn.Linear(G_R5_LEN, 192), nn.GELU(), zlin(192, d))
            self.r5_shop_card = zlin(F_CARD, d)          # identity of a playing card on offer
            self.r5_shop_aux = zlin(16 + 12 + 12, d)     # its enhancement / edition / seal
            # reach and capacity: the x5 global columns (reach budget, cards outside the window,
            # clipping counters) and the query context of the reach head
            self.r5_x5g = nn.Sequential(nn.Linear(X5["G_LEN"], 64), nn.GELU(), zlin(64, d))
            self.r5_reach = nn.Parameter(torch.zeros(d))
            with torch.no_grad():
                self.type_head.weight[A_REACH].zero_()
                self.type_head.bias[A_REACH] = 0.0

        # --- build goals (additive, zero-init, no bias: goal none adds exactly 0) ----------
        if self.build_goals:
            self.build_glob = zlin(G_BUILD_LEN, d, bias=False)

        # --- type skip connection: global vector -> action-type logits (additive, zero-init last
        # layer). Registered last, so its parameters come after every other one (an optimizer state
        # or an EMA list saved without the branch keeps its order). docs/TYPE_SKIP.md
        self.has_type_skip = bool(type_skip)
        if self.has_type_skip:
            self.type_skip = nn.Sequential(nn.Linear(GLOBAL_LEN, TYPE_SKIP_HIDDEN), nn.ReLU(),
                                           zlin(TYPE_SKIP_HIDDEN, self.n_types))

        # static tables as buffers
        self.register_buffer("SUB", torch.from_numpy(_SUB_NP), persistent=False)
        self.register_buffer(
            "SUB_SIZES", torch.from_numpy(_SUB_SIZES_NP), persistent=False)
        self.register_buffer(
            "TGT_TABLE", torch.from_numpy(TGT_TABLE_NP), persistent=False)
        self.register_buffer(
            "MODELED", torch.from_numpy(MODELED_TYPES[:self.n_types].copy()), persistent=False)
        # constants for the static (sync-free) path; non-persistent so the
        # state_dict (and every existing checkpoint) is unchanged.
        self.register_buffer(
            "SUBF", torch.from_numpy(_SUB_NP.astype(np.float32)),
            persistent=False)
        self.register_buffer(
            "PTR_HEAD", torch.from_numpy(_PTR_HEAD_NP[:self.n_types].copy()), persistent=False)
        self.register_buffer(
            "END_SHOP_COL",
            (torch.arange(self.n_types) == A_END_SHOP).unsqueeze(0), persistent=False)
        self.register_buffer(
            "AR_HAND", torch.arange(self.L.n_hand).unsqueeze(0), persistent=False)
        self.register_buffer(
            "REACH_SRC", (torch.arange(self.L.n_hand) >= HAND_WINDOW).unsqueeze(0), persistent=False)
        self.register_buffer(
            "REACH_DST", (torch.arange(self.L.n_hand) < HAND_WINDOW).unsqueeze(0), persistent=False)
        self.register_buffer(
            "AR_TGT", torch.arange(MAX_TGT).unsqueeze(0), persistent=False)
        self.register_buffer(
            "AR_JOK", torch.arange(self.L.n_jok).unsqueeze(0), persistent=False)
        self.register_buffer(
            "AR_HT", torch.arange(N_HAND_TYPES), persistent=False)
        idx, padb = _build_ptr_tables(self.L)
        self.register_buffer("PTR_LOGIT_IDX", idx, persistent=False)
        self.register_buffer("PTR_PADBIAS", padb, persistent=False)
        self.register_buffer("FALSE_COL", torch.zeros(1, 1, dtype=torch.bool),
                             persistent=False)
        self.register_buffer("ZERO_COL", torch.zeros(1, 1), persistent=False)

    # ---------------------------------------------------------------------
    # env revision 5: rows past the old capacities
    # ---------------------------------------------------------------------

    def _merge_r5(self, obs: dict, masks: dict) -> tuple[dict, dict]:
        """Lift an obs / mask dict of the env (base arrays + the `x5` rows past the old
        capacities, shapes of `env_spec()["X5"]`) to the arrays of the revision-5 layout:
        hand (B,32,F), jokers / jokers_x / jokers_id (B,16,..), consumables (B,8,..),
        shop / shop_id / shop_x (B,15,..), the matching masks, `shop_card_r5` (the playing
        card identity rows of the shop, zero for the voucher rows past the old ones) and
        `x5_g` (the global columns). Missing `x5` keys are read as zeros, so an observation
        of an older env (no x5 arrays) works and means "nothing past the old capacities".
        Dicts that were merged already (hand has the full width) pass through."""
        if obs["hand"].shape[1] == self.L.n_hand:
            return obs, masks
        X = X5
        B = obs["hand"].shape[0]
        dev = obs["hand"].device

        def blk(key, off, rows, cols, dtype=torch.float32):
            x = obs.get(key)
            if x is None:
                return torch.zeros(B, rows, cols, dtype=dtype, device=dev)
            return x[:, off:off + rows * cols].reshape(B, rows, cols).to(dtype)

        def ids(off, n):
            x = obs.get("x5_id")
            if x is None:
                return torch.zeros(B, n, dtype=torch.long, device=dev)
            return x[:, off:off + n]

        o = dict(obs)
        o["hand"] = torch.cat([obs["hand"], blk("x5", X["HAND"], X["HAND_X5"], F_CARD, obs["hand"].dtype)], 1)
        o["jokers"] = torch.cat([obs["jokers"], blk("x5", X["JOKERS"], X["JOK_X5"], F_JOKER, obs["jokers"].dtype)], 1)
        o["jokers_x"] = torch.cat([obs["jokers_x"], blk("x5", X["JOKERS_X"], X["JOK_X5"], X["F_JOKER_X"],
                                                      obs["jokers_x"].dtype)], 1)
        o["jokers_id"] = torch.cat([obs["jokers_id"], ids(X["ID_JOKERS"], X["JOK_X5"])], 1)
        o["consumables"] = torch.cat([obs["consumables"], blk("x5", X["CONS"], X["CONS_X5"], F_CONS,
                                                              obs["consumables"].dtype)], 1)
        o["consumables_id"] = torch.cat([obs["consumables_id"], ids(X["ID_CONS"], X["CONS_X5"])], 1)
        o["shop"] = torch.cat([obs["shop"], blk("x5", X["SHOP"], X["VOUCH_X5"], F_SHOP, obs["shop"].dtype)], 1)
        o["shop_id"] = torch.cat([obs["shop_id"], ids(X["ID_SHOP"], X["VOUCH_X5"])], 1)
        o["shop_x"] = torch.cat([obs["shop_x"], torch.zeros(B, X["VOUCH_X5"], obs["shop_x"].shape[-1],
                                                           dtype=obs["shop_x"].dtype, device=dev)], 1)
        tok = obs["tok_r5"][:, R5T_SHOP0:R5T_SHOP0 + N_SHOP]
        o["shop_card_r5"] = torch.cat([tok, torch.zeros(B, X["VOUCH_X5"], F_CARD, dtype=tok.dtype, device=dev)], 1)
        o["x5_g"] = (obs["x5"][:, X["G"]:X["G"] + X["G_LEN"]] if "x5" in obs
                     else torch.zeros(B, X["G_LEN"], device=dev))

        def mblk(key, off, n):
            x = masks.get("mask_x5")
            if x is None:
                return torch.zeros(B, n, dtype=torch.bool, device=dev)
            return x[:, off:off + n]

        m = dict(masks)
        m["card_mask"] = torch.cat([masks["card_mask"], mblk("card_mask", X["M_CARD"], X["HAND_X5"])], 1)
        m["card_forced_mask"] = torch.cat([masks["card_forced_mask"], mblk("", X["M_FORCED"], X["HAND_X5"])], 1)
        m["joker_mask"] = torch.cat([masks["joker_mask"], mblk("", X["M_JOKER_SELL"], X["JOK_X5"])], 1)
        m["joker_move_mask"] = torch.cat([masks["joker_move_mask"], mblk("", X["M_JOKER_MOVE"], X["JOK_X5"])], 1)
        m["consumable_sell_mask"] = torch.cat(
            [masks["consumable_sell_mask"], mblk("", X["M_CONS_SELL"], X["CONS_X5"])], 1)
        m["consumable_use_mask"] = torch.cat(
            [masks["consumable_use_mask"], mblk("", X["M_CONS_USE"], X["CONS_X5"])], 1)
        m["shop_mask"] = torch.cat([masks["shop_mask"], mblk("", X["M_SHOP_BUY"], X["VOUCH_X5"])], 1)
        m["shop_buy_and_use_mask"] = torch.cat(
            [masks["shop_buy_and_use_mask"],
             torch.zeros(B, X["VOUCH_X5"], dtype=torch.bool, device=dev)], 1)
        tbx = masks.get("use_target_bounds_x5")
        if tbx is None:
            tbx = torch.full((B, X["CONS_X5"], 2), -1, dtype=masks["use_target_bounds"].dtype, device=dev)
        m["use_target_bounds"] = torch.cat([masks["use_target_bounds"], tbx.to(masks["use_target_bounds"].dtype)], 1)
        return o, m

    # ---------------------------------------------------------------------
    # encoder
    # ---------------------------------------------------------------------

    def _tokens(self, obs: dict[str, torch.Tensor]):
        """Entity tokens (B, N_TOKENS, d) + presence mask (B, N_TOKENS)."""
        B = obs["hand"].shape[0]
        d = self.d_model
        hand, jok, cons = obs["hand"], obs["jokers"], obs["consumables"]
        shop, pack, glob = obs["shop"], obs["pack"], obs["global"]

        def card_emb(x):  # (B, n, F_CARD) -> (B, n, 16 + 12 + 12)
            return torch.cat([
                self.enh_emb(x[..., C_ENH].long().clamp_(0, 15)),
                self.ed_emb(x[..., C_ED].long().clamp_(0, 7)),
                self.seal_emb(x[..., C_SEAL].long().clamp_(0, 7)),
            ], -1)

        def card_aux(x):  # (B, n, F_CARD) -> (B, n, d)
            return self.card_aux_proj(card_emb(x))

        t_hand = self.card_proj(hand) + card_aux(hand)
        t_jok = (self.joker_proj(jok) + self.id_emb(obs["jokers_id"])
                 + self.joker_ed_proj(self.ed_emb(jok[..., J_ED].long().clamp_(0, 7))))
        t_cons = self.cons_proj(cons) + self.id_emb(obs["consumables_id"])
        t_shop = (self.shop_proj(shop) + self.id_emb(obs["shop_id"])
                  + self.shop_ed_proj(self.ed_emb(shop[..., S_ED].long().clamp_(0, 7))))
        t_pack = (self.card_proj(pack) + card_aux(pack)
                  + self.id_emb(obs["pack_id"])
                  + self.pack_ce_proj(obs["pack_effect"]))

        # obs v2 H1: masked sum-pool the modified-deck-card joint tokens (shared
        # card encoder), giving the net the rank<->enh/seal/edition linkage the
        # marginal histograms can't express.
        dmod = obs["deck_mods"]
        t_dmod = self.card_proj(dmod) + card_aux(dmod)
        dmod_pool = (t_dmod * (dmod[..., C_PRESENT] > 0.5).unsqueeze(-1).float()).sum(1)
        if self.obs_r5:
            # env revision 5: the modified-card list continues past MAX_DECK_MODS rows
            dx = obs["tok_r5"][:, R5T_DECK_X0:]
            t_dx = self.card_proj(dx) + card_aux(dx)
            dmod_pool = dmod_pool + (t_dx * (dx[..., C_PRESENT] > 0.5).unsqueeze(-1).float()).sum(1)

        gids = obs["global_ids"]
        g_in = torch.cat([
            glob, obs["deck_remaining"], obs["deck_aux"], dmod_pool,
            self.blind_emb(gids[:, 0].clamp(0, N_BLINDS)),
            self.blind_emb(gids[:, 1].clamp(0, N_BLINDS)),
            self.voucher_emb(gids[:, 2].clamp(0, 63)),
            self.id_emb(gids[:, 3].clamp(0, CATALOG)),
        ], -1)
        t_glob = self.global_mlp(g_in).unsqueeze(1)

        if self.has_desc:
            # one pass of the MLP over the whole (tiny) table, then a lookup
            e_cat = self.desc_cat(self.DESC_CAT) * self.DESC_CAT_NZ
            e_bl = self.desc_blind(self.DESC_BLIND) * self.DESC_BLIND_NZ
            t_jok = t_jok + F.embedding(obs["jokers_id"], e_cat)
            t_cons = t_cons + F.embedding(obs["consumables_id"], e_cat)
            t_shop = t_shop + F.embedding(obs["shop_id"], e_cat)
            t_pack = t_pack + F.embedding(obs["pack_id"], e_cat)
            t_glob = t_glob + (F.embedding(gids[:, 0].clamp(0, N_BLINDS), e_bl)
                               + F.embedding(gids[:, 1].clamp(0, N_BLINDS), e_bl)
                               + F.embedding(gids[:, 3].clamp(0, CATALOG), e_cat)).unsqueeze(1)

        if self.obs_v4:
            pv = self._pv_split(obs)
            self._pv = pv          # reused by the heads of this same forward
            t_hand = t_hand + self.v4_hand(pv["hand_pv"])
            t_jok = t_jok + self.v4_jok(obs["jokers_x"])
            t_shop = t_shop + self.v4_shop(obs["shop_x"])
            t_pack = t_pack + self.v4_pack(obs["pack_x"])
            t_glob = t_glob + self.v4_glob(pv["g4"]).unsqueeze(1)
        if self.obs_r5:
            sc = obs["shop_card_r5"]
            t_shop = t_shop + self.r5_shop_card(sc) + self.r5_shop_aux(card_emb(sc))
            t_glob = t_glob + self.r5_glob(obs["g_r5"].float()).unsqueeze(1)
            t_glob = t_glob + self.r5_x5g(obs["x5_g"].float()).unsqueeze(1)
        if self.build_goals:
            gb = obs.get("g_build")
            if gb is not None:
                t_glob = t_glob + self.build_glob(gb.float()).unsqueeze(1)

        toks = torch.cat([t_hand, t_jok, t_cons, t_shop, t_pack, t_glob], 1)
        toks = toks + self.pos_emb.weight.unsqueeze(0)
        toks = self.tok_norm(toks)

        present = torch.cat([
            hand[..., C_PRESENT] > 0.5,
            jok[..., J_PRESENT] > 0.5,
            cons[..., CO_PRESENT] > 0.5,
            shop[..., S_PRESENT] > 0.5,
            pack[..., C_PRESENT] > 0.5,
            torch.ones(B, 1, dtype=torch.bool, device=toks.device),
        ], 1)

        return toks, present

    def _pv_derive(self, obs: dict[str, torch.Tensor], rows: int | None = None) -> dict:
        """Features derived on the GPU from the engine's raw preview block
        (static shapes, no sync). All are zero when no preview is shown.

        f_p (B,N_SUB,F_PP)  per PLAY subset: pv_ok, hand-type one-hot, l_score,
            l_chips, l_mult, delta_best (log-score below the best play, [-1,0]),
            dollars, n_scoring, n_played, clears, rejected, luck_dependent,
            ox, margin vs remaining requirement, margin vs per-hand pace.
        f_d (B,N_SUB,F_PD)  per DISCARD subset: pv_valid, log-score of the best
            play still available from the cards KEPT, its delta to the current
            best, whether it alone clears, its pace margin, cards discarded /5.
        hand_pv (B,16,F_HPV) per hand card: in the best play, loss of best
            score if the card were gone, same-rank count /4, same-suit count /8.
        g4 (B,*) global: g_pv, best-play hand type one-hot, share of cards that
            can be discarded without lowering the best play, g_x.
        """
        rows = N_SUB if rows is None else rows
        sp = obs["sub_play"][:, :rows].float()
        gpv = obs["g_pv"].float()
        hand = obs["hand"].float()
        B = sp.shape[0]
        ok = sp[..., SP_OK] > 0.5                                   # (B,N_SUB)
        okf = ok.float()
        l_score = sp[..., SP_LSCORE] * okf
        best_l, best_idx = l_score.max(-1)                          # (B,)
        any_ok = ok.any(-1)
        anyf = any_ok.float()
        ht_oh = (sp[..., SP_TYPE].long().clamp(0, N_HAND_TYPES - 1).unsqueeze(-1)
                 == self.AR_HT).float() * okf.unsqueeze(-1)
        l_rem = gpv[:, GPV_LREM].unsqueeze(-1)
        l_pace = gpv[:, GPV_LPACE].unsqueeze(-1)
        f_p = torch.cat([
            okf.unsqueeze(-1), ht_oh,
            l_score.unsqueeze(-1), (sp[..., SP_LCHIPS] * okf).unsqueeze(-1),
            (sp[..., SP_LMULT] * okf).unsqueeze(-1),
            ((l_score - best_l.unsqueeze(-1)).clamp(-1.0, 0.0) * okf).unsqueeze(-1),
            sp[..., SP_DOLLARS:SP_NPLAYED + 1] * okf.unsqueeze(-1),
            sp[..., SP_CLEARS:SP_OX + 1] * okf.unsqueeze(-1),
            ((4.0 * (l_score - l_rem)).clamp(-1.0, 1.0) * okf).unsqueeze(-1),
            ((4.0 * (l_score - l_pace)).clamp(-1.0, 1.0) * okf).unsqueeze(-1),
        ], -1)

        # best previewed play using only a given set of kept slots: subset-max
        # closure over the 2^W slot masks (W gathers on a (B,2^W) table).
        g = l_score.new_zeros(B, _FULL_MASK + 1).index_copy(1, self.SUB_BITS[:rows], l_score)
        for b in range(HAND_WINDOW):
            g = torch.maximum(g, g[:, self.DROP_BIT[b]])
        kept = g[:, self.KEPT_IDX[:rows]]                           # (B,rows)
        f_d = torch.stack([
            anyf.unsqueeze(-1).expand(-1, rows),
            kept,
            (kept - best_l.unsqueeze(-1)).clamp(-1.0, 0.0) * anyf.unsqueeze(-1),
            ((kept >= l_rem) & (kept > 0)).float(),
            (4.0 * (kept - l_pace)).clamp(-1.0, 1.0) * anyf.unsqueeze(-1),
            self.SUB_K5[:rows].unsqueeze(0).expand(B, -1),
        ], -1)

        in_best = self.SUBF[best_idx] * anyf.unsqueeze(-1)          # (B,W) (best_idx < rows)
        card_loss = (4.0 * (best_l.unsqueeze(-1) - g[:, self.EXCL_IDX])).clamp(0.0, 1.0) \
            * anyf.unsqueeze(-1)
        present = hand[..., C_PRESENT] > 0.5
        rank_oh = hand[..., C_RANK:C_RANK + 13]
        suit_oh = hand[..., C_SUIT:C_SUIT + 4]
        rank_mult = (rank_oh * rank_oh.sum(1, keepdim=True)).sum(-1) / 4.0
        suit_mult = (suit_oh * suit_oh.sum(1, keepdim=True)).sum(-1) / 8.0
        padw = hand.new_zeros(B, hand.shape[1] - HAND_WINDOW)
        hand_pv = torch.stack([
            torch.cat([in_best, padw], 1), torch.cat([card_loss, padw], 1),
            rank_mult, suit_mult], -1) * present.float().unsqueeze(-1)
        # normalised by the ORIGINAL 8 slots (bit-identical for hands of <= 8
        # cards; a 9-10 card hand can exceed 1)
        n_free = ((card_loss < 1e-6) & present[:, :HAND_WINDOW]).float().sum(-1, keepdim=True) \
            / float(BASE_WINDOW)
        best_type = F.one_hot(gpv[:, GPV_BEST_TYPE].long().clamp(0, N_HAND_TYPES - 1),
                              N_HAND_TYPES).float() * anyf.unsqueeze(-1)
        g4 = torch.cat([gpv, best_type, n_free * anyf.unsqueeze(-1), obs["g_x"].float()], -1)
        return {"f_p": f_p, "f_d": f_d, "hand_pv": hand_pv, "g4": g4}

    def _pv_split(self, obs: dict[str, torch.Tensor]) -> dict:
        """Derived preview features, honouring `self.ext_rows`.

        Dense (`ext_rows` None): `_pv_derive` over all N_SUB rows. Split: the
        BASE rows (the original 218, every hand of <= 8 cards lives there) for
        every sample, and the full derivation only for up to E gathered samples
        that hold more than BASE_WINDOW cards; their per-sample features
        (hand_pv, g4, the base rows' f_p / f_d: "best play", "kept" and
        "card_loss" depend on ALL rows) are overwritten from the full
        derivation and their extension rows are returned separately
        (`f_p_x`, `f_d_x`, gathered by `idx`; `sel` marks the real needy ones).
        Exact iff at most E samples are needy; the dense path costs 2.9x the
        rows for the ~1% of states that need them."""
        E = self.ext_rows
        if E is None or N_SUB == N_SUB_BASE:
            pv = self._pv_derive(obs, N_SUB)
            pv["idx"] = None
            return pv
        pv = self._pv_derive(obs, N_SUB_BASE)
        pv["idx"] = None
        if E == 0:
            return pv
        B = obs["hand"].shape[0]
        E = min(E, B)
        needy = (obs["hand"][..., C_PRESENT] > 0.5).sum(-1) > BASE_WINDOW
        idx = torch.topk(needy.to(torch.float32), E).indices               # (E,) distinct samples
        sel = needy[idx]                                                    # which are real
        full = self._pv_derive({k: obs[k][idx] for k in ("hand", "sub_play", "g_pv", "g_x")}, N_SUB)

        def put(base, part):
            cur = base[idx]
            new = torch.where(sel.view(E, *([1] * (cur.dim() - 1))), part, cur)
            return base.index_copy(0, idx, new)

        for k in ("hand_pv", "g4"):
            pv[k] = put(pv[k], full[k])
        pv["f_p"] = put(pv["f_p"], full["f_p"][:, :N_SUB_BASE])
        pv["f_d"] = put(pv["f_d"], full["f_d"][:, :N_SUB_BASE])
        pv["f_p_x"], pv["f_d_x"] = full["f_p"][:, N_SUB_BASE:], full["f_d"][:, N_SUB_BASE:]
        pv["idx"], pv["sel"] = idx, sel
        return pv

    def with_ext(self, ext_rows):
        """Context manager: run forwards with `ext_rows` (None = dense)."""
        pol = self

        class _Ctx:
            def __enter__(self_):
                self_.old = pol.ext_rows
                pol.ext_rows = ext_rows

            def __exit__(self_, *a):
                pol.ext_rows = self_.old
        return _Ctx()

    def _attend_legacy(self, toks, present):
        """Reference encoder: stock nn.TransformerEncoder (slow path)."""
        return self.encoder(toks, src_key_padding_mask=~present)

    @staticmethod
    def _block_static(lyr, x, amask):
        B, S, d = x.shape
        H = lyr.self_attn.num_heads
        hd = d // H
        h = F.layer_norm(x, (d,), lyr.norm1.weight, lyr.norm1.bias, lyr.norm1.eps)
        qkv = F.linear(h, lyr.self_attn.in_proj_weight, lyr.self_attn.in_proj_bias)
        q, k, v = qkv.view(B, S, 3, H, hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=amask)
        a = a.transpose(1, 2).reshape(B, S, d)
        x = x + F.linear(a, lyr.self_attn.out_proj.weight,
                         lyr.self_attn.out_proj.bias)
        h = F.layer_norm(x, (d,), lyr.norm2.weight, lyr.norm2.bias, lyr.norm2.eps)
        return x + lyr.linear2(F.gelu(lyr.linear1(h)))

    def _attend_static(self, toks, present):
        """Hand-written pre-norm blocks over the SAME parameters as
        self.encoder.layers (no state_dict change): fused SDPA + bool key mask,
        no nested-tensor / fast-path dispatch. With self.grad_checkpoint set,
        each block is recomputed in backward (activation memory ~1/n_layers of
        the encoder's, ~+30% update time)."""
        B, S, d = toks.shape
        # (B,1,1,S) bool, True = attend. The global token is always present so
        # no query row is fully masked.
        amask = present.view(B, 1, 1, S)
        x = toks
        for lyr in self.encoder.layers:
            if self.grad_checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    self._block_static, lyr, x, amask, use_reentrant=False)
            else:
                x = self._block_static(lyr, x, amask)
        return x

    def _encode(self, obs: dict[str, torch.Tensor], static: bool = True,
                k_tokens: int | None = None, return_present: bool = False):
        toks, present = self._tokens(obs)
        n_tokens = self.L.n_tokens
        if static and k_tokens is not None and k_tokens < n_tokens:
            # Compact: stable-partition present tokens to the front, run the
            # encoder on the first K only, scatter back to the token slots
            # (dropped/absent slots -> 0; no head reads an absent token).
            B, _, d = toks.shape
            _, idx = torch.sort(present.to(torch.int8), dim=1, descending=True,
                                stable=True)
            idx = idx[:, :k_tokens]
            idx3 = idx.unsqueeze(-1).expand(-1, -1, d)
            pk = present.gather(1, idx)
            ok = self.out_norm(self._attend_static(toks.gather(1, idx3), pk))
            out = ok.new_zeros(B, n_tokens, d).scatter(1, idx3, ok)
            # the revision-5 layout has 93 slots: pool over the K compacted tokens (the same set of
            # present tokens, so the same pooled vector) instead of all of them
            pool_src = (ok, pk) if self.L.r5 else None
        else:
            out = (self._attend_static(toks, present) if static
                   else self._attend_legacy(toks, present))
            out = self.out_norm(out)
            pool_src = None

        # attention pooling over present tokens
        po, pm = pool_src if pool_src is not None else (out, present)
        scores = (self.pool_k(po) @ self.pool_q).masked_fill(~pm, NEG_INF)
        w = F.softmax(scores, -1).unsqueeze(-1)
        pooled = (po * w).sum(1)
        trunk = self.trunk(torch.cat([pooled, out[:, self.L.t_glob]], -1))
        if return_present:
            return out, trunk, present
        return out, trunk

    # ---------------------------------------------------------------------
    # mask plumbing
    # ---------------------------------------------------------------------

    def _subset_masks(self, masks):
        """(B,N_SUB) play mask, (B,N_SUB) discard mask over the static table."""
        cardw = masks["card_mask"][:, :HAND_WINDOW]             # (B,W)
        forced = masks["card_forced_mask"]                      # (B,16)
        sub = self.SUB.unsqueeze(0)                             # (1,N_SUB,W)
        ok = ~(sub & ~cardw.unsqueeze(1)).any(-1)               # subset ⊆ legal
        fw = forced[:, :HAND_WINDOW]
        ok &= ~(fw.unsqueeze(1) & ~sub).any(-1)                 # forced ⊆ subset
        ok &= ~forced[:, HAND_WINDOW:].any(-1, keepdim=True)    # far forced -> none
        sizes = self.SUB_SIZES.unsqueeze(0)
        sb = masks["select_bounds"]                             # (B,2,2)
        play = ok & (sizes >= sb[:, 0, 0:1]) & (sizes <= sb[:, 0, 1:2])
        disc = ok & (sizes >= sb[:, 1, 0:1]) & (sizes <= sb[:, 1, 1:2])
        ps = masks.get("play_sub_mask")                         # build goals (all True without one)
        if ps is not None:
            play = play & ps
        return play, disc

    def _aura_ok(self, hand):
        """Cards Aura may be aimed at. Face-down tokens show no edition, and in
        the real game a hidden card can be clicked and used on (a hidden edition
        just leaves the Use button inactive, a no-op in the env), so env revision
        5 allows them; earlier revisions needed a face-up editionless card."""
        ed_free = hand[..., C_ED] < 0.5
        if self.obs_r5:
            return ed_free
        return ed_free & (hand[..., C_FACE_DOWN] < 0.5)

    def _type_mask(self, masks, play_m, disc_m):
        tm = masks["action_type_mask"][:, :self.n_types] & self.MODELED.unsqueeze(0)
        tm = tm.clone()
        tm[:, A_PLAY] &= play_m.any(-1)
        tm[:, A_DISCARD] &= disc_m.any(-1)
        return tm

    # ---------------------------------------------------------------------
    # hand-target head (autoregressive pointer, teacher-forced when given)
    # ---------------------------------------------------------------------

    def _run_targets(self, trunk, out, obs, rows, src_tok, lo, hi, is_aura,
                     given=None, greedy=False):
        """rows: index tensor into batch. Returns (tgt (n,MAX_TGT), ntgt,
        logp, ent) for those rows."""
        n = rows.shape[0]
        dev = trunk.device
        if n == 0:
            z = torch.zeros(0, dtype=torch.long, device=dev)
            return (torch.full((0, MAX_TGT), -1, dtype=torch.long, device=dev),
                    z, torch.zeros(0, device=dev), torch.zeros(0, device=dev))
        hand = obs["hand"][rows]
        avail = hand[..., C_PRESENT] > 0.5                       # (n,16)
        aura_ok = self._aura_ok(hand)
        avail = avail & torch.where(is_aura.unsqueeze(-1), aura_ok,
                                    torch.ones_like(avail))
        keys = self.tgt_k(out[rows, T_HAND:T_HAND + MAX_HAND])   # (n,16,dk)
        stop_k = self.tgt_stop.expand(n, 1, -1)
        keys = torch.cat([keys, stop_k], 1)                      # (n,17,dk)
        ctx = self.tgt_ctx(trunk[rows]) + src_tok                # (n,d)

        tgt = torch.full((n, MAX_TGT), -1, dtype=torch.long, device=dev)
        count = torch.zeros(n, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        logp = torch.zeros(n, device=dev)
        ent = torch.zeros(n, device=dev)
        taken = torch.zeros_like(avail)

        for step in range(int(hi.max().item()) if n else 0):
            active = ~done & (count < hi)
            if not active.any():
                break
            q = self.tgt_q(ctx + self.tgt_step_emb(count.clamp(0, MAX_TGT)))
            logits = (keys @ q.unsqueeze(-1)).squeeze(-1) * self.tgt_scale
            can_pick = avail & ~taken & (count < hi).unsqueeze(-1)
            can_stop = (count >= lo).unsqueeze(-1)
            m = torch.cat([can_pick, can_stop], -1)
            # safety: an active row must have something legal
            m[:, MAX_HAND] |= ~m.any(-1)
            logits = _masked_categorical(logits, m)
            if given is not None:
                # replay: stored target at this position, or STOP when the
                # stored sequence ended early (-1 padding).
                g = (given[:, step] if step < given.shape[1]
                     else torch.full_like(count, -1))
                pick = torch.where(g >= 0, g.clamp(min=0),
                                   torch.full_like(count, MAX_HAND))
            else:
                pick = _sample(logits, greedy)
            lp, en = _logp_ent(logits, pick)
            upd = active
            logp = logp + torch.where(upd, lp, torch.zeros_like(lp))
            ent = ent + torch.where(upd, en, torch.zeros_like(en))
            is_stop = pick == MAX_HAND
            sel = upd & ~is_stop
            if sel.any():
                tgt[sel, count[sel]] = pick[sel]
                taken[sel.nonzero(as_tuple=True)[0], pick[sel]] = True
                count = count + sel.long()
            done = done | (upd & is_stop)
        return tgt, count, logp, ent

    # ---------------------------------------------------------------------
    # main: sample or evaluate
    # ---------------------------------------------------------------------

    # ---------------------------------------------------------------------
    # move-joker head (two-step autoregressive pointer over joker slots)
    # ---------------------------------------------------------------------

    def _run_move_joker(self, trunk, out, rows, jmove, given_from=None,
                        given_to=None, greedy=False):
        """rows: batch indices with a_type == A_MOVE_J. Returns
        (from (n,), to (n,), logp (n,), ent (n,)). The composite logp is the
        sum of the `from` and `to` categorical logprobs -- sampled and
        evaluated by the identical two-step decomposition so the PPO ratio is
        exact (the eval path teacher-forces `from`/`to`, re-masks `to` using
        that forced `from`, and re-derives both logprobs)."""
        n = rows.shape[0]
        dev = trunk.device
        jtok = out[rows, T_JOKER:T_JOKER + MAX_JOKERS]        # (n,MAX_JOKERS,d)
        m = jmove[rows]                                       # (n,MAX_JOKERS) bool
        ar = torch.arange(n, device=dev)

        # step 1: pick `from` over movable joker slots.
        from_logits = _masked_categorical(
            self.ptr_move_from(trunk[rows], jtok), m)
        if given_from is not None:
            from_pick = given_from.clamp(min=0)
        else:
            from_pick = _sample(from_logits, greedy)
        lp_f, en_f = _logp_ent(from_logits, from_pick)

        # step 2: pick `to` over movable slots != from, query conditioned on
        # the chosen from-token (engine requires from != to; both in 0..n).
        from_tok = jtok[ar, from_pick]                        # (n,d)
        to_query = trunk[rows] + self.move_from_ctx(from_tok)
        to_mask = m.clone()
        to_mask[ar, from_pick] = False
        # safety: if a row somehow has no other movable slot, keep it defined
        to_mask[~to_mask.any(-1), 0] = True
        to_logits = _masked_categorical(
            self.ptr_move_to(to_query, jtok), to_mask)
        if given_to is not None:
            to_pick = given_to.clamp(min=0)
        else:
            to_pick = _sample(to_logits, greedy)
        lp_t, en_t = _logp_ent(to_logits, to_pick)

        return from_pick, to_pick, lp_f + lp_t, en_f + en_t

    def _pack_bounds(self, obs, rows, slot):
        """Target bounds for pick_pack_card: static table capped by hand size."""
        pid = obs["pack_id"][rows].gather(1, slot.unsqueeze(1)).squeeze(1)
        lo_hi = self.TGT_TABLE[pid]                              # (n,2)
        hand_n = (obs["hand"][rows][..., C_PRESENT] > 0.5).sum(-1)
        lo = lo_hi[:, 0]
        hi = torch.minimum(lo_hi[:, 1], hand_n)
        is_aura = pid == AURA_ID
        # untargeted entries have (0,0)
        return lo, hi, is_aura

    def forward_legacy(self, obs, masks, actions=None, greedy=False):
        assert not self.obs_v4, "the legacy reference path predates obs v4"
        """REFERENCE implementation (data-dependent control flow, ~15 GPU->host
        syncs per call). Kept only as the oracle for tests/test_policy_static.py.
        actions None -> sample (or greedy); else evaluate stored actions.

        Returns dict with: a_type, a_sub, a_ptr, a_tgt, a_ntgt, valid (all
        int64 tensors), logp, entropy, value.
        """
        out, trunk = self._encode(obs, static=False)
        value = self.value_head(trunk).squeeze(-1)
        B = value.shape[0]
        dev = value.device

        play_m, disc_m = self._subset_masks(masks)
        type_m = self._type_mask(masks, play_m, disc_m)
        valid = type_m.any(-1)
        # keep sampling well-defined for fallback rows (loss-masked later)
        type_m_safe = type_m.clone()
        type_m_safe[~valid, A_END_SHOP] = True

        type_raw = self.type_head(trunk)
        if self.has_type_skip:
            # (the legacy path may run under autocast: keep the type head's dtype, a zero stays 0)
            type_raw = type_raw + self.type_skip(obs["global"].float()).to(type_raw.dtype)
        type_logits = _masked_categorical(type_raw, type_m_safe)
        if actions is None:
            a_type = _sample(type_logits, greedy)
        else:
            # invalid (fallback) rows replay as END_SHOP -- the type forced
            # legal above -- so their logp stays finite; the trainer masks
            # them out of the policy loss via `valid`.
            a_type = torch.where(
                actions["a_type"] >= 0, actions["a_type"].clamp(min=0),
                torch.full_like(actions["a_type"], A_END_SHOP))
        lp_type, ent_type = _logp_ent(type_logits, a_type)
        logp = lp_type
        entropy = ent_type

        a_sub = torch.full((B,), -1, dtype=torch.long, device=dev)
        a_ptr = torch.full((B,), -1, dtype=torch.long, device=dev)
        a_tgt = torch.full((B, MAX_TGT), -1, dtype=torch.long, device=dev)
        a_ntgt = torch.zeros(B, dtype=torch.long, device=dev)

        # ---- subset head (play / discard) --------------------------------
        sub_rows = ((a_type == A_PLAY) | (a_type == A_DISCARD)).nonzero(
            as_tuple=True)[0]
        if sub_rows.numel():
            e = self.sub_card(out[sub_rows, T_HAND:T_HAND + HAND_WINDOW])   # (n,W,dk)
            sub_e = self.SUB.to(e.dtype) @ e                      # (n,N_SUB,dk)
            h = self.sub_mlp(sub_e + self.sub_ctx(trunk[sub_rows]).unsqueeze(1))
            is_play = (a_type[sub_rows] == A_PLAY).unsqueeze(-1)
            logits = torch.where(
                is_play, self.play_out(h).squeeze(-1),
                self.discard_out(h).squeeze(-1))
            m = torch.where(is_play, play_m[sub_rows], disc_m[sub_rows])
            logits = _masked_categorical(logits, m)
            if actions is None:
                pick = _sample(logits, greedy)
            else:
                pick = actions["a_sub"][sub_rows].clamp(min=0)
            lp, en = _logp_ent(logits, pick)
            logp = logp.index_add(0, sub_rows, lp)
            entropy = entropy.index_add(0, sub_rows, en)
            a_sub[sub_rows] = pick

        # ---- pointer heads ------------------------------------------------
        def run_ptr(tcode, ptr, tok_lo, tok_hi, mask):
            rows = (a_type == tcode).nonzero(as_tuple=True)[0]
            if not rows.numel():
                return rows, None
            logits = ptr(trunk[rows], out[rows, tok_lo:tok_hi])
            logits = _masked_categorical(logits, mask[rows])
            if actions is None:
                pick = _sample(logits, greedy)
            else:
                pick = actions["a_ptr"][rows].clamp(min=0)
            lp, en = _logp_ent(logits, pick)
            nonlocal logp, entropy
            logp = logp.index_add(0, rows, lp)
            entropy = entropy.index_add(0, rows, en)
            a_ptr[rows] = pick
            return rows, pick

        run_ptr(A_SELL_J, self.ptr_sell_joker, T_JOKER, T_JOKER + MAX_JOKERS,
                masks["joker_mask"])
        run_ptr(A_SELL_C, self.ptr_sell_cons, T_CONS, T_CONS + MAX_CONS,
                masks["consumable_sell_mask"])
        use_rows, use_pick = run_ptr(
            A_USE_C, self.ptr_use_cons, T_CONS, T_CONS + MAX_CONS,
            masks["consumable_use_mask"])
        run_ptr(A_BUY, self.ptr_buy, T_SHOP, T_SHOP + N_SHOP,
                masks["shop_mask"])
        run_ptr(A_BUY_USE, self.ptr_buy_use, T_SHOP, T_SHOP + MAX_SHOP_CARDS,
                masks["shop_buy_and_use_mask"][:, :MAX_SHOP_CARDS])
        run_ptr(A_OPEN_PACK, self.ptr_open_pack, T_SHOP + SHOP_PACK_ROW0,
                T_SHOP + SHOP_PACK_ROW0 + N_PACKS, masks["pack_open_mask"])
        pick_rows, pick_pick = run_ptr(
            A_PICK_PACK, self.ptr_pick_pack, T_PACK, T_PACK + MAX_PACK,
            masks["pack_mask"])

        # ---- move-joker head ---------------------------------------------
        # store `from` in a_ptr and `to` in a_tgt[:,0] (disjoint from the
        # hand-target rows, which are USE_C/PICK_PACK only); a_ntgt=1 marks it.
        mj_rows = (a_type == A_MOVE_J).nonzero(as_tuple=True)[0]
        if mj_rows.numel():
            gf = actions["a_ptr"][mj_rows] if actions is not None else None
            gt = (actions["a_tgt"][mj_rows][:, 0]
                  if actions is not None else None)
            fr, to, lp, en = self._run_move_joker(
                trunk, out, mj_rows, masks["joker_move_mask"],
                given_from=gf, given_to=gt, greedy=greedy)
            logp = logp.index_add(0, mj_rows, lp)
            entropy = entropy.index_add(0, mj_rows, en)
            a_ptr[mj_rows] = fr
            a_tgt[mj_rows, 0] = to
            a_ntgt[mj_rows] = 1

        # ---- hand targets -------------------------------------------------
        # use_consumable: bounds from the exported mask
        if use_rows is not None and use_rows.numel():
            tb = masks["use_target_bounds"][use_rows]             # (n,4,2)
            b = tb.gather(1, use_pick.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
            lo, hi = b[:, 0].clamp(min=0), b[:, 1].clamp(min=0)
            need = hi > 0
            if need.any():
                r = use_rows[need]
                pk = use_pick[need]
                is_aura = obs["consumables_id"][r].gather(
                    1, pk.unsqueeze(1)).squeeze(1) == AURA_ID
                src = out[r, T_CONS + pk]
                given = actions["a_tgt"][r] if actions is not None else None
                tgt, cnt, lp, en = self._run_targets(
                    trunk, out, obs, r, src, lo[need], hi[need], is_aura,
                    given=given, greedy=greedy)
                logp = logp.index_add(0, r, lp)
                entropy = entropy.index_add(0, r, en)
                a_tgt[r] = tgt
                a_ntgt[r] = cnt

        # pick_pack_card: bounds from the static consumable table
        if pick_rows is not None and pick_rows.numel():
            lo, hi, is_aura = self._pack_bounds(obs, pick_rows, pick_pick)
            need = hi > 0
            if need.any():
                r = pick_rows[need]
                pk = pick_pick[need]
                src = out[r, T_PACK + pk]
                given = actions["a_tgt"][r] if actions is not None else None
                tgt, cnt, lp, en = self._run_targets(
                    trunk, out, obs, r, src, lo[need], hi[need], is_aura[need],
                    given=given, greedy=greedy)
                logp = logp.index_add(0, r, lp)
                entropy = entropy.index_add(0, r, en)
                a_tgt[r] = tgt
                a_ntgt[r] = cnt

        return {
            "a_type": torch.where(valid, a_type,
                                  torch.full_like(a_type, -1)),
            "a_sub": a_sub, "a_ptr": a_ptr, "a_tgt": a_tgt, "a_ntgt": a_ntgt,
            "valid": valid.long(), "logp": logp, "entropy": entropy,
            "value": value,
        }

    # ---------------------------------------------------------------------

    @torch.no_grad()
    def act_legacy(self, obs, masks, greedy=False):
        return self.forward_legacy(obs, masks, actions=None, greedy=greedy)

    def evaluate_legacy(self, obs, masks, actions):
        return self.forward_legacy(obs, masks, actions=actions)

    # ---------------------------------------------------------------------
    # STATIC, SYNC-FREE PATH (default). Same factorization, masks, parameters
    # and entropy definition as forward_legacy; every head is computed densely
    # for all rows and the taken branch is selected with where/gather by a_type.
    # No .item()/nonzero/boolean-index assignment/python branching on tensors.
    # ---------------------------------------------------------------------

    def _subset_masks_static(self, masks):
        """Same predicate as _subset_masks, as small float matmuls instead of
        a (B,N_SUB,W) boolean broadcast."""
        cardw = masks["card_mask"][:, :HAND_WINDOW]
        forced = masks["card_forced_mask"]
        subf = self.SUBF                                          # (N_SUB,W)
        bad_card = (~cardw).float() @ subf.t()                    # >0: uses an illegal card
        miss_forced = forced[:, :HAND_WINDOW].float() @ (1.0 - subf).t()  # >0: forced card not in subset
        ok = (bad_card < 0.5) & (miss_forced < 0.5)
        ok = ok & ~forced[:, HAND_WINDOW:].any(-1, keepdim=True)
        sizes = self.SUB_SIZES.unsqueeze(0)
        sb = masks["select_bounds"]
        play = ok & (sizes >= sb[:, 0, 0:1]) & (sizes <= sb[:, 0, 1:2])
        disc = ok & (sizes >= sb[:, 1, 0:1]) & (sizes <= sb[:, 1, 1:2])
        ps = masks.get("play_sub_mask")                         # build goals (all True without one)
        if ps is not None:
            play = play & ps
        return play, disc

    def _pv_branch(self, f_p, f_d, is_play):
        """`where(is_play, pv_play(f_p), pv_disc(f_d))` evaluating ONE MLP per row.

        The static path computes both subset heads densely and keeps one; with
        N_SUB = 637 rows the two (B,N_SUB,64) MLP stacks were a large part of
        the head's time and of the update's saved activations. Here the row's
        branch is selected on the (tiny) weights instead: `f` = play features
        or the discard features zero-padded to F_PP, per-row first / second
        layer weights from `where(is_play, W_play, W_disc)` and two batched
        matmuls. Same function (gradients reach both branches' parameters
        through the weight selection, exactly the rows that used them), a
        fraction of the work and memory."""
        B, N, _ = f_p.shape
        ip = is_play.view(B, 1, 1)
        l1p, l2p, l1d, l2d = self.pv_play[0], self.pv_play[2], self.pv_disc[0], self.pv_disc[2]
        pad = F_PP - F_PD
        f = torch.where(ip, f_p, F.pad(f_d, (0, pad)))                               # (B,N,F_PP)
        w1 = torch.where(ip, l1p.weight, F.pad(l1d.weight, (0, pad)))                # (B,64,F_PP)
        b1 = torch.where(is_play.view(B, 1), l1p.bias, l1d.bias)                     # (B,64)
        h = F.gelu(torch.baddbmm(b1.unsqueeze(1), f, w1.transpose(1, 2)))            # (B,N,64)
        w2 = torch.where(ip, l2p.weight, l2d.weight)                                 # (B,dk,64)
        b2 = torch.where(is_play.view(B, 1), l2p.bias, l2d.bias)                     # (B,dk)
        return torch.baddbmm(b2.unsqueeze(1), h, w2.transpose(1, 2))                 # (B,N,dk)

    def _tgt_scan(self, trunk, hand_tok, hand, src_tok, lo, hi, is_aura, need,
                  given, greedy, reach=None):
        """Fixed-iteration (MAX_TGT) autoregressive hand-target head for ALL
        rows; rows with need==False (or hi==0) are never active.

        reach (env revision 5): `(is_reach (B,), card_forced (B,n_hand))`. The reach action
        is two picks on this same head: step 0 over the held cards OUTSIDE the play window
        (the card to bring in), step 1 over the window cards that are not forced (the card it
        displaces); its rows have lo = hi = 2. Other rows are untouched.

        Equivalent to the reference loop: a row stays active iff its previous
        step picked a card (not STOP) and count < hi, so at step s an active row
        has count == s and its pick lands in slot s (no scatter needed). The
        (count < hi) term of the reference can_pick mask only matters for
        inactive rows, whose logp/entropy are discarded anyway."""
        B = trunk.shape[0]
        n_hand = self.L.n_hand
        present = hand[..., C_PRESENT] > 0.5                     # (B,n_hand)
        avail = present
        aura_ok = self._aura_ok(hand)
        avail = avail & (aura_ok | ~is_aura.unsqueeze(-1))
        keys = self.tgt_k(hand_tok)                              # (B,n_hand,dk)
        keys = torch.cat([keys, self.tgt_stop.expand(B, 1, -1)], 1)
        ctx = self.tgt_ctx(trunk) + src_tok                      # (B,d)

        count = torch.zeros(B, dtype=torch.long, device=trunk.device)
        active = need & (hi > 0)
        logp = ent = None
        tg = []
        for step in range(MAX_TGT):
            if reach is not None and step < 2:
                is_reach, forced = reach
                ra = present & (self.REACH_SRC if step == 0 else (self.REACH_DST & ~forced))
                avail = torch.where(is_reach.unsqueeze(-1), ra, avail)
            q = self.tgt_q(ctx + self.tgt_step_emb(count))
            logits = (keys @ q.unsqueeze(-1)).squeeze(-1) * self.tgt_scale
            can_stop = (count >= lo) | ~avail.any(-1)
            m = torch.cat([avail, can_stop.unsqueeze(-1)], -1)
            logits = torch.where(m, logits, NEG_INF)
            if given is not None:
                g = given[:, step]
                pick = torch.where(g >= 0, g.clamp(min=0), n_hand)
            else:
                pick = _sample_static(logits, greedy)
            lp, en = _logp_ent_static(logits, pick)
            lp = torch.where(active, lp, 0.0)
            en = torch.where(active, en, 0.0)
            logp = lp if logp is None else logp + lp
            ent = en if ent is None else ent + en
            sel = active & (pick != n_hand)
            tgt_s = torch.where(sel, pick, -1)
            tg.append(tgt_s)
            avail = avail & (self.AR_HAND != tgt_s.unsqueeze(-1))
            count = count + sel
            active = sel & (count < hi)
        return torch.stack(tg, -1), count, logp, ent

    def _heads_static(self, obs, masks, out, trunk, actions, greedy):
        """All heads, fp32. out (B,N_TOKENS,d), trunk (B,d_trunk) float32."""
        B = trunk.shape[0]
        value = self.value_head(trunk).squeeze(-1)
        # ONE split of the token axis instead of ~17 overlapping slices of `out`:
        # the backward of every slice materialises a full (B,45,d) zero tensor
        # and adds it (~9% of the update's GPU time); split's backward is a
        # single concat and the sub-slices below only cost group-sized tensors.
        L = self.L
        g_hand, g_jok, g_cons, g_shop, g_pack, _ = out.split(
            [L.n_hand, L.n_jok, L.n_cons, L.n_shop, MAX_PACK, 1], 1)
        groups = ((L.t_hand, g_hand), (L.t_joker, g_jok), (L.t_cons, g_cons),
                  (L.t_shop, g_shop), (L.t_pack, g_pack))

        def window(t0, w):
            for g0, gt in groups:
                if g0 <= t0 < g0 + gt.shape[1]:
                    return gt[:, t0 - g0:t0 - g0 + w]
            raise AssertionError((t0, w))

        play_m, disc_m = self._subset_masks_static(masks)
        tm = (masks["action_type_mask"][:, :self.n_types] & self.MODELED.unsqueeze(0)).clone()
        tm[:, A_PLAY] &= play_m.any(-1)
        tm[:, A_DISCARD] &= disc_m.any(-1)
        valid = tm.any(-1)
        tm = tm | (~valid.unsqueeze(-1) & self.END_SHOP_COL)

        # ---- stage 1: action type ---------------------------------------
        type_raw = self.type_head(trunk)
        if self.has_type_skip:
            # the type skip connection (docs/TYPE_SKIP.md): fp32 like every head here (autocast is
            # off in this function); its zero-initialised last layer adds exactly 0
            type_raw = type_raw + self.type_skip(obs["global"].float())
        type_logits = _masked_categorical(type_raw, tm)
        if actions is None:
            a_type = _sample_static(type_logits, greedy)
        else:
            at = actions["a_type"]
            a_type = torch.where(at >= 0, at.clamp(min=0),
                                 torch.full_like(at, A_END_SHOP))
        lp_type, ent_type = _logp_ent_static(type_logits, a_type)
        logp, entropy = lp_type, ent_type

        is_play = a_type == A_PLAY
        is_sub = is_play | (a_type == A_DISCARD)
        hidx = self.PTR_HEAD[a_type]                              # (B,) -1 = none
        has_ptr = hidx >= 0
        has2 = is_sub | has_ptr
        is_move = a_type == A_MOVE_J
        is_use = a_type == A_USE_C
        is_pk = a_type == A_PICK_PACK

        # ---- stage 2a: play/discard subset (dense over N_SUB) -----------
        e = self.sub_card(g_hand[:, :HAND_WINDOW])               # (B,W,dk)
        lin = self.sub_mlp[0]
        # sub_mlp[0](SUB@e + ctx) == SUB@(e W^T) + (ctx W^T + b): same math,
        # one fewer (B,N_SUB,dk)x(dk,dk) matmul and one fewer saved tensor.
        ew = F.linear(e, lin.weight)                              # (B,W,dk)
        cw = F.linear(self.sub_ctx(trunk), lin.weight, lin.bias)  # (B,dk)
        w_sel = torch.where(is_play.unsqueeze(-1), self.play_out.weight[0],
                            self.discard_out.weight[0])           # (B,dk)
        b_sel = torch.where(is_play, self.play_out.bias[0],
                            self.discard_out.bias[0])

        def score_rows(subf, ew_, cw_, fp_, fd_, play_, w_, b_):
            """logits of the subset rows `subf` (one batch)."""
            pre = subf @ ew_ + cw_.unsqueeze(1)                   # (b,rows,dk)
            skip = 0.0
            if self.obs_v4:
                # preview features enter the scorer (pre-activation) and a
                # linear skip to the logit; play rows use f_p, discard rows f_d.
                pre = pre + self._pv_branch(fp_, fd_, play_)
                skip = torch.where(play_.unsqueeze(-1),
                                   self.pv_play_skip(fp_).squeeze(-1),
                                   self.pv_disc_skip(fd_).squeeze(-1))
            h = F.gelu(pre)
            return torch.bmm(h, w_.unsqueeze(-1)).squeeze(-1) + b_.unsqueeze(-1) + skip

        pv = None
        if self.obs_v4:
            pv = getattr(self, "_pv", None)
            if pv is None:
                pv = self._pv_split(obs)
        if pv is not None and pv.get("idx") is not None or (
                pv is not None and self.ext_rows == 0 and N_SUB != N_SUB_BASE):
            # row split: base rows for everybody ...
            sub_b = score_rows(self.SUBF[:N_SUB_BASE], ew, cw, pv["f_p"], pv["f_d"], is_play, w_sel, b_sel)
            ext = sub_b.new_full((B, N_SUB - N_SUB_BASE), NEG_INF)
            if pv["idx"] is not None:
                # ... extension rows only for the gathered needy samples
                idx, sel = pv["idx"], pv["sel"]
                sub_x = score_rows(self.SUBF[N_SUB_BASE:], ew[idx], cw[idx], pv["f_p_x"], pv["f_d_x"],
                                   is_play[idx], w_sel[idx], b_sel[idx])
                sub_x = torch.where(sel.unsqueeze(-1), sub_x, torch.full_like(sub_x, NEG_INF))
                ext = ext.index_copy(0, idx, sub_x)
            sub_logits = torch.cat([sub_b, ext], 1)
        else:
            sub_logits = score_rows(self.SUBF, ew, cw, pv["f_p"] if pv else None,
                                    pv["f_d"] if pv else None, is_play, w_sel, b_sel)
        sub_logits = _masked_categorical(
            sub_logits, torch.where(is_play.unsqueeze(-1), play_m, disc_m))

        # ---- stage 2b: pointer heads (dense, row-selected) --------------
        # Q for the 8 trunk-queried heads in ONE projection (weights are
        # concatenated per call so gradients still reach each Pointer's own
        # parameters). K stays per head, on that head's token window only (a
        # fused all-token K projection is ~7x more FLOPs). Window logits are
        # concatenated and re-laid-out to (B,8,10) with one static gather.
        ptrs = [self.ptr_sell_joker, self.ptr_sell_cons, self.ptr_use_cons,
                self.ptr_buy, self.ptr_buy_use, self.ptr_open_pack,
                self.ptr_pick_pack, self.ptr_move_from]
        dk = self.ptr_buy.q.out_features
        qall = F.linear(trunk, torch.cat([q_.q.weight for q_ in ptrs], 0),
                        torch.cat([q_.q.bias for q_ in ptrs], 0)
                        ).view(B, len(ptrs), dk)
        wl = []
        for h, (q_, (t0, w)) in enumerate(zip(ptrs, L.ptr_windows)):
            kh = q_.k(window(t0, w))                             # (B,w,dk)
            wl.append((kh @ qall[:, h].unsqueeze(-1)).squeeze(-1))
        lcat = torch.cat(wl + [self.ZERO_COL.expand(B, 1)], 1) * self.ptr_buy.scale
        lwin = lcat[:, self.PTR_LOGIT_IDX]                              # (B,8,10)
        mcat = torch.cat([
            masks["joker_mask"], masks["consumable_sell_mask"],
            masks["consumable_use_mask"], masks["shop_mask"],
            masks["shop_buy_and_use_mask"][:, :MAX_SHOP_CARDS],
            masks["pack_open_mask"], masks["pack_mask"],
            masks["joker_move_mask"], self.FALSE_COL.expand(B, 1)], 1)  # (B,51)
        mwin = mcat[:, self.PTR_LOGIT_IDX]                              # (B,8,10)
        stack = torch.where(mwin, lwin, NEG_INF) + self.PTR_PADBIAS      # (B,8,10)
        sel = stack.gather(
            1, hidx.clamp(min=0).view(B, 1, 1).expand(B, 1, L.ptr_w)).squeeze(1)
        sel = F.pad(sel, (0, N_SUB - L.ptr_w), value=NEG_PAD)     # (B,N_SUB)

        logits2 = torch.where(is_sub.unsqueeze(-1), sub_logits, sel)
        if actions is None:
            pick2 = _sample_static(logits2, greedy)
        else:
            pick2 = torch.where(is_sub, actions["a_sub"],
                                actions["a_ptr"]).clamp(min=0)
        lp2, en2 = _logp_ent_static(logits2, pick2)
        zero = torch.zeros_like(lp2)
        logp = logp + torch.where(has2, lp2, zero)
        entropy = entropy + torch.where(has2, en2, zero)
        m1 = torch.full_like(pick2, -1)
        a_sub = torch.where(is_sub, pick2, m1)
        a_ptr = torch.where(has_ptr, pick2, m1)

        # ---- stage 3a: move-joker `to` step (dense) ---------------------
        jtok = g_jok
        fpick = torch.where(is_move, pick2, torch.zeros_like(pick2)).clamp(
            0, L.n_jok - 1)
        from_tok = jtok.gather(
            1, fpick.view(B, 1, 1).expand(B, 1, jtok.shape[-1])).squeeze(1)
        to_query = trunk + self.move_from_ctx(from_tok)
        to_mask = masks["joker_move_mask"] & (self.AR_JOK != fpick.unsqueeze(-1))
        to_mask = to_mask | (~to_mask.any(-1, keepdim=True)
                             & (self.AR_JOK == 0))
        to_logits = _masked_categorical(
            self.ptr_move_to(to_query, jtok), to_mask)
        if actions is None:
            to_pick = _sample_static(to_logits, greedy)
        else:
            # a_tgt[:, 0] is the move `to` slot only on move rows; on
            # use_consumable / pick_pack rows it is a HAND slot (up to 15), which
            # would overrun this 10-wide gather (the value is discarded for
            # those rows, but an out-of-range gather index is a device assert).
            to_pick = actions["a_tgt"][:, 0].clamp(0, L.n_jok - 1)
        lp_t, en_t = _logp_ent_static(to_logits, to_pick)
        logp = logp + torch.where(is_move, lp_t, torch.zeros_like(lp_t))
        entropy = entropy + torch.where(is_move, en_t, torch.zeros_like(en_t))

        # ---- stage 3b: hand targets (use_consumable / pick_pack_card) ---
        hand = obs["hand"]
        upick = torch.where(is_use, pick2, torch.zeros_like(pick2)).clamp(
            0, L.n_cons - 1)
        b = masks["use_target_bounds"].gather(
            1, upick.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)    # (B,2)
        lo_u, hi_u = b[:, 0].clamp(min=0), b[:, 1].clamp(min=0)
        aura_u = obs["consumables_id"].gather(
            1, upick.unsqueeze(1)).squeeze(1) == AURA_ID
        ppick = torch.where(is_pk, pick2, torch.zeros_like(pick2)).clamp(
            0, MAX_PACK - 1)
        pid = obs["pack_id"].gather(1, ppick.unsqueeze(1)).squeeze(1)
        lo_hi = self.TGT_TABLE[pid]
        hand_n = (hand[..., C_PRESENT] > 0.5).sum(-1)
        lo_p, hi_p = lo_hi[:, 0], torch.minimum(lo_hi[:, 1], hand_n)
        aura_p = pid == AURA_ID
        lo = torch.where(is_use, lo_u, lo_p)
        hi = torch.where(is_use, hi_u, hi_p)
        is_aura = torch.where(is_use, aura_u, aura_p)
        need = (is_use | is_pk) & (hi > 0)
        reach = None
        if self.obs_r5:
            # the reach action: two picks (outside card, window card) on the same head
            is_reach = a_type == A_REACH
            lo = torch.where(is_reach, torch.full_like(lo, 2), lo)
            hi = torch.where(is_reach, torch.full_like(hi, 2), hi)
            need = need | is_reach
            is_aura = is_aura & ~is_reach
            reach = (is_reach, masks["card_forced_mask"])
        d = out.shape[-1]
        src = torch.where(
            is_use.unsqueeze(-1),
            g_cons.gather(
                1, upick.view(B, 1, 1).expand(B, 1, d)).squeeze(1),
            g_pack.gather(
                1, ppick.view(B, 1, 1).expand(B, 1, d)).squeeze(1))
        if reach is not None:
            # a reach row has no pack and no consumable: its context is the learned reach vector ALONE.
            # (Adding it to the pack-slot-0 token made the log-prob depend on the K bucket: under token
            # compaction an absent token is exactly 0, in the dense K=93 path it is whatever attention left.)
            src = torch.where(reach[0].unsqueeze(-1), self.r5_reach.expand_as(src), src)
        given = actions["a_tgt"] if actions is not None else None
        tgt, cnt, lp_g, en_g = self._tgt_scan(
            trunk, g_hand, hand, src, lo, hi, is_aura, need, given, greedy, reach=reach)
        logp = logp + lp_g
        entropy = entropy + en_g

        # move rows: `to` rides in a_tgt[:,0] with a_ntgt=1 (disjoint from the
        # target rows, which are USE_C/PICK_PACK only).
        a_tgt = torch.where(is_move.unsqueeze(-1) & (self.AR_TGT == 0),
                            to_pick.unsqueeze(-1), tgt)
        a_ntgt = torch.where(is_move, torch.ones_like(cnt), cnt)

        return {
            "a_type": torch.where(valid, a_type, torch.full_like(a_type, -1)),
            "a_sub": a_sub, "a_ptr": a_ptr, "a_tgt": a_tgt, "a_ntgt": a_ntgt,
            "valid": valid.long(), "logp": logp, "entropy": entropy,
            "value": value,
        }

    def forward(self, obs, masks, actions=None, greedy=False, k_tokens=None):
        """actions None -> sample (or greedy); else evaluate stored actions.

        Static-shape, sync-free. Heads (logits, log_softmax, value) always run
        in fp32: when called under torch.autocast only the encoder + trunk use
        the low-precision dtype. Returns dict: a_type, a_sub, a_ptr, a_tgt,
        a_ntgt, valid, n_tok (int64), logp, entropy, value (float32).

        k_tokens (optional, one of K_BUCKETS): run the transformer on only the
        first K present tokens of each row. EXACT iff every row has
        n_tok <= k_tokens (use token_counts_np()/pick_k() on the host batch;
        out["n_tok"] lets the caller verify afterwards). Default None = all 45.
        HAZARD: a row with n_tok > k_tokens is silently WRONG (its overflow
        tokens are dropped) and cannot be detected here without a GPU sync;
        call check_k_tokens(out, k_tokens) outside any CUDA graph when
        debugging, or pick k_tokens from token_counts_np() on the host batch.
        """
        if self.obs_r5:
            obs, masks = self._merge_r5(obs, masks)
        out, trunk, present = self._encode(obs, True, k_tokens, True)
        with torch.autocast(device_type=trunk.device.type, enabled=False):
            res = self._heads_static(obs, masks, out.float(), trunk.float(),
                                     actions, greedy)
        self._pv = None
        res["n_tok"] = present.sum(1)
        return res

    @torch.no_grad()
    def act_packed(self, obs, masks, greedy=False, k_tokens=None):
        """Sample (or greedy) and return TWO tensors for a single D2H copy:
        ipack (B, IP_COLS) int64 = [a_type, a_sub, a_ptr, a_ntgt, valid,
        a_tgt0..2, n_tok]  and  fpack (B, 3) float32 = [logp, entropy, value]."""
        o = self.forward(obs, masks, actions=None, greedy=greedy,
                         k_tokens=k_tokens)
        ipack = torch.cat([
            o["a_type"].unsqueeze(-1), o["a_sub"].unsqueeze(-1),
            o["a_ptr"].unsqueeze(-1), o["a_ntgt"].unsqueeze(-1),
            o["valid"].unsqueeze(-1), o["a_tgt"], o["n_tok"].unsqueeze(-1)], -1)
        fpack = torch.stack([o["logp"], o["entropy"], o["value"]], -1)
        return ipack, fpack

    @torch.no_grad()
    def act(self, obs, masks, greedy=False, k_tokens=None):
        """Same dict as before plus 'ipack'/'fpack' (see act_packed); the
        per-field tensors are views into those packs."""
        ipack, fpack = self.act_packed(obs, masks, greedy, k_tokens)
        return unpack_act(ipack, fpack)

    def evaluate(self, obs, masks, actions, k_tokens=None):
        return self.forward(obs, masks, actions=actions, k_tokens=k_tokens)


def check_k_tokens(out: dict, k_tokens: int | None) -> None:
    """Debug guard for the k_tokens compaction hazard: raises ValueError if any
    row of a forward()/act()/evaluate() result had more present tokens than
    k_tokens (those rows' outputs are wrong). Syncs the GPU (reads n_tok.max())
    - never call it inside a CUDA graph or on the hot path."""
    if k_tokens is None:
        return
    mx = int(out["n_tok"].max())
    if mx > k_tokens:
        raise ValueError(f"k_tokens={k_tokens} < max n_tok={mx}: compacted "
                         f"results are invalid for the overflowing rows")


def _x5_rows_np(obs_np: dict, off: int, rows: int, cols: int, col: int) -> np.ndarray:
    """Presence column `col` of the `rows` x `cols` block at `off` of the `x5` array
    (None when the observation has no x5 array: an older env)."""
    x = obs_np.get("x5")
    if x is None:
        return None
    x = np.asarray(x)
    return x[:, off:off + rows * cols].reshape(x.shape[0], rows, cols)[..., col]


def token_counts_np(obs_np: dict) -> np.ndarray:
    """Host-side per-row present-token count (same predicate as the encoder's
    presence mask, + the always-present global token). obs_np: numpy obs dict. With the
    env-revision-5 `x5` rows present it also counts the hand / joker / consumable /
    voucher tokens past the old capacities (they are tokens of an obs_r5 net)."""
    n = (np.asarray(obs_np["hand"])[..., C_PRESENT] > 0.5).sum(-1) + 1
    n = n + (np.asarray(obs_np["jokers"])[..., J_PRESENT] > 0.5).sum(-1)
    n = n + (np.asarray(obs_np["consumables"])[..., CO_PRESENT] > 0.5).sum(-1)
    n = n + (np.asarray(obs_np["shop"])[..., S_PRESENT] > 0.5).sum(-1)
    n = n + (np.asarray(obs_np["pack"])[..., C_PRESENT] > 0.5).sum(-1)
    if HAS_X5 and "x5" in obs_np:
        X = X5
        for off, rows, cols, col in ((X["HAND"], X["HAND_X5"], F_CARD, C_PRESENT),
                                     (X["JOKERS"], X["JOK_X5"], F_JOKER, J_PRESENT),
                                     (X["CONS"], X["CONS_X5"], F_CONS, CO_PRESENT),
                                     (X["SHOP"], X["VOUCH_X5"], F_SHOP, S_PRESENT)):
            n = n + (_x5_rows_np(obs_np, off, rows, cols, col) > 0.5).sum(-1)
    return n


def needy_count_np(obs_np: dict) -> int:
    """Host-side number of rows holding more than BASE_WINDOW (8) hand cards:
    the rows the subset head's extension rows are for (see
    `BalatroPolicy._pv_split`)."""
    h = np.asarray(obs_np["hand"])[..., C_PRESENT] > 0.5   # > BASE_WINDOW cards <=> slot BASE_WINDOW is held
    return int((h.sum(-1) > BASE_WINDOW).sum())


def pick_ext(n_needy: int, n_rows: int) -> int | None:
    """Static `ext_rows` for a batch of `n_rows` with `n_needy` needy rows: the
    size of the gather (n_rows // 8, at least 8) when it holds them, else None
    (dense). One value per batch size keeps a single graph per token bucket."""
    e = max(8, n_rows // 8)
    return e if n_needy <= e else None


def pick_k(max_count: int, buckets=K_BUCKETS) -> int:
    """Smallest K bucket that holds max_count present tokens (`buckets` = the net's
    `k_buckets`; the default is the revision 3 / 4 set)."""
    for k in buckets:
        if max_count <= k:
            return k
    return buckets[-1]


def unpack_act(ipack: torch.Tensor, fpack: torch.Tensor) -> dict:
    """Packed act() outputs -> the per-field dict (views, no copies)."""
    return {
        "a_type": ipack[:, IP_TYPE], "a_sub": ipack[:, IP_SUB],
        "a_ptr": ipack[:, IP_PTR], "a_ntgt": ipack[:, IP_NTGT],
        "valid": ipack[:, IP_VALID], "a_tgt": ipack[:, IP_TGT:IP_TGT + MAX_TGT],
        "n_tok": ipack[:, IP_NTOK],
        "logp": fpack[:, FP_LOGP], "entropy": fpack[:, FP_ENT],
        "value": fpack[:, FP_VALUE], "ipack": ipack, "fpack": fpack,
    }


def unpack_ipack_np(ip: np.ndarray):
    """Host-side split of a transferred ipack -> (a_type, a_sub, a_ptr, a_tgt,
    a_ntgt) numpy views, the argument order actions_to_dicts() expects."""
    return (ip[:, IP_TYPE], ip[:, IP_SUB], ip[:, IP_PTR],
            ip[:, IP_TGT:IP_TGT + MAX_TGT], ip[:, IP_NTGT])


# --------------------------------------------------------------------------
# action struct -> engine action dicts
# --------------------------------------------------------------------------

def _widen_pos_emb(w: torch.Tensor, L: Layout) -> torch.Tensor:
    """Token-slot embedding of the base layout (45 rows) in the slots of layout `L`: every
    base slot keeps its row, the added hand / joker / consumable slots start as a copy of the
    last base slot of their group (a card past slot 15 is "one more low card"), the added
    voucher rows as a copy of the voucher row. The groups stay in the same order, so a small
    board is the same set of tokens with the same embeddings."""
    B = BASE_LAYOUT
    assert w.shape[0] == B.n_tokens, w.shape
    rows = []
    for t0, n_old, n_new in ((B.t_hand, B.n_hand, L.n_hand), (B.t_joker, B.n_jok, L.n_jok),
                             (B.t_cons, B.n_cons, L.n_cons)):
        rows.append(w[t0:t0 + n_old])
        if n_new > n_old:
            rows.append(w[t0 + n_old - 1:t0 + n_old].expand(n_new - n_old, -1))
    rows.append(w[B.t_shop:B.t_shop + B.n_shop])
    if L.n_shop > B.n_shop:
        rows.append(w[B.t_shop + SHOP_VOUCHER_ROW:B.t_shop + SHOP_VOUCHER_ROW + 1].expand(L.n_shop - B.n_shop, -1))
    rows.append(w[B.t_pack:])          # pack rows and the global token
    return torch.cat(rows, 0).clone()


def adapt_state_dict(sd: dict, policy: "BalatroPolicy") -> dict:
    """A checkpoint's weights in the shapes of `policy`: strips a `_orig_mod.`
    prefix, pads the action-type head with zero rows up to the policy's width
    (a net built before env revision 5 has 17 rows, an obs_r5 net 19) and widens
    the token-slot embedding of a base-layout checkpoint (45 slots) to the
    revision-5 layout (see `_widen_pos_emb`). The zero rows mean the new actions
    start at logit 0 and their weights learn from there; until they are legal
    nothing changes."""
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    pe = sd.get("pos_emb.weight")
    if pe is not None and pe.shape[0] == BASE_LAYOUT.n_tokens and policy.n_tokens != pe.shape[0]:
        sd["pos_emb.weight"] = _widen_pos_emb(pe, policy.L)
    w, b = sd.get("type_head.weight"), sd.get("type_head.bias")
    n = policy.n_types
    if w is not None and w.shape[0] < n:
        sd["type_head.weight"] = torch.cat([w, w.new_zeros(n - w.shape[0], w.shape[1])], 0)
        sd["type_head.bias"] = torch.cat([b, b.new_zeros(n - b.shape[0])], 0)
    elif w is not None and w.shape[0] > n:
        # an obs_r5 checkpoint into a net without the revision-5 action: only legal when
        # the extra row is the untouched zero row
        extra_w, extra_b = w[n:], b[n:]
        assert not extra_w.abs().any() and not extra_b.abs().any(), (
            "the checkpoint's reroll_boss / reach head is trained; build the policy with obs_r5=True")
        sd["type_head.weight"], sd["type_head.bias"] = w[:n], b[:n]
    return sd


def load_r4_checkpoint(policy: "BalatroPolicy", state: dict,
                       new_prefixes: tuple = ("r5_", "build_", "type_skip.")) -> list:
    """Load a revision-4 (or older) checkpoint into `policy`, typically a net built
    with obs_r5=True: every weight the checkpoint has is copied, the type head is
    padded with a zero row, and the revision-5 branches (`r5_*`) stay at their zero
    init, so the loaded net computes the checkpoint's function on observations
    whose revision-5 columns are zero and whose reroll_boss is masked. Returns the
    list of parameter names that were left at their init; refuses to leave any that
    does not start with one of `new_prefixes` (pass ("r5_", "v4_", "pv_") to also
    accept a revision-3 checkpoint)."""
    sd = adapt_state_dict(state, policy)
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith(new_prefixes)]
    assert not bad and not unexpected, (bad, unexpected)
    return list(missing)


def actions_to_dicts(a_type, a_sub, a_ptr, a_tgt, a_ntgt,
                     cons_ids: np.ndarray, pack_ids: np.ndarray) -> list[dict]:
    """Convert one batch of sampled action structs to balatro_env dicts.

    cons_ids (B, MAX_CONS) / pack_ids (B, MAX_PACK): catalog ids from the obs
    (to keep The Death's click order; every other target set is sent sorted
    ascending -- the engine's own legal_actions enumeration order).
    Rows with a_type == -1 are fallback rows: caller must fill them from
    env.legal_actions(i).

    Every hand index in the dicts (``cards`` / ``targets``) is a WINDOW slot,
    what the hand tokens and ``a_sub`` use; the dicts carry ``"slots":
    "window"`` and the env translates them to real hand positions in the
    current state (they differ only while a Cerulean Bell card is forced
    outside the window). ``env.legal_actions()`` dicts are in real positions
    and carry no such key.
    """
    out: list[dict] = []
    for i in range(len(a_type)):
        t = int(a_type[i])
        if t < 0:
            out.append(None)  # fallback, filled by caller
            continue
        if t in (A_PLAY, A_DISCARD):
            out.append({"type": t, "cards": list(SUBSETS[int(a_sub[i])]),
                        "slots": "window"})
        elif t in (A_SELL_J, A_SELL_C, A_BUY, A_BUY_USE, A_OPEN_PACK):
            out.append({"type": t, "index": int(a_ptr[i])})
        elif t == A_MOVE_J:
            # from -> to (Rust Action::MoveJoker(from, to)); to stored in a_tgt[0]
            out.append({"type": t, "index": int(a_ptr[i]),
                        "to": int(a_tgt[i][0])})
        elif t == A_REACH:
            # swap the window-space hand slot a_tgt[0] (outside the window) with the window
            # slot a_tgt[1] (Rust Action::Reach)
            out.append({"type": t, "cards": [int(a_tgt[i][0]), int(a_tgt[i][1])],
                        "slots": "window"})
        elif t == A_USE_C:
            idx = int(a_ptr[i])
            n = int(a_ntgt[i])
            tg = [int(x) for x in a_tgt[i][:n]]
            if n and cons_ids[i, idx] != DEATH_ID:
                tg.sort()
            out.append({"type": t, "index": idx, "targets": tg, "slots": "window"})
        elif t == A_PICK_PACK:
            idx = int(a_ptr[i])
            n = int(a_ntgt[i])
            tg = [int(x) for x in a_tgt[i][:n]]
            if n and pack_ids[i, idx] != DEATH_ID:
                tg.sort()
            out.append({"type": t, "index": idx, "targets": tg, "slots": "window"})
        else:
            out.append({"type": t})
    return out


class StaticBatch:
    """Fixed-address device buffers for one (obs, masks) batch of a given size.

    ONE pinned host staging buffer + ONE host->device copy per step instead of
    ~28 per-tensor transfers (to_torch). `.obs` / `.masks` are torch views
    (stable addresses, spec dtypes: int32 bounds widened to int64) into the
    device buffer, so they can double as CUDA-graph inputs. Contents are only
    valid until the next load(); copy what you need to keep.
    """

    def __init__(self, obs_np: dict, mask_np: dict, device):
        self.device = torch.device(device)
        layout, off = [], 0
        for group, d in (("obs", obs_np), ("masks", mask_np)):
            for k, a in d.items():
                a = np.asarray(a)
                dt = np.dtype(np.int64) if a.dtype == np.int32 else a.dtype
                nb = a.size * dt.itemsize
                layout.append((group, k, off, a.shape, dt))
                off += (nb + 63) // 64 * 64
        self.nbytes = off
        pin = self.device.type == "cuda"
        self.host = torch.empty(off, dtype=torch.uint8, pin_memory=pin)
        self.dev = torch.empty(off, dtype=torch.uint8, device=self.device)
        host_np = self.host.numpy()
        t_of = {np.dtype(np.float32): torch.float32, np.dtype(np.int64): torch.int64,
                np.dtype(np.bool_): torch.bool}
        self.obs: dict[str, torch.Tensor] = {}
        self.masks: dict[str, torch.Tensor] = {}
        self._copies = []     # (numpy staging view, key, group)
        for group, k, o, shape, dt in layout:
            nb = int(np.prod(shape)) * dt.itemsize
            nv = host_np[o:o + nb].view(dt).reshape(shape)
            tv = self.dev[o:o + nb].view(t_of[dt]).view(shape)
            (self.obs if group == "obs" else self.masks)[k] = tv
            self._copies.append((nv, k, group))
        self._ev = torch.cuda.Event() if self.device.type == "cuda" else None

    def load(self, obs_np: dict, mask_np: dict):
        if self._ev is not None:
            self._ev.synchronize()      # previous async H2D must have drained
        for nv, k, group in self._copies:
            np.copyto(nv, np.asarray((obs_np if group == "obs" else mask_np)[k]),
                      casting="same_kind")
        self.dev.copy_(self.host, non_blocking=True)
        if self._ev is not None:
            self._ev.record()
        return self.obs, self.masks


class GraphActor:
    """policy.act replayed from CUDA graphs over a StaticBatch (fixed N).

    Sync-free + static shapes make the whole sampling forward capturable.
    Sampling randomness comes from the default CUDA generator, whose philox
    offset advances on every replay (verified in tests/test_policy_static.py),
    so each call resamples. Weights are read from the live parameters, so
    optimizer updates (in-place) are picked up without re-capture.

    One graph per token bucket K in `buckets` (default K_BUCKETS): each step
    the host counts present tokens in the numpy obs it is about to upload and
    replays the smallest bucket that fits, so the transformer runs on ~K
    instead of 45 token slots with EXACTLY the same outputs. buckets=(45,)
    disables compaction.

    Row split (`BalatroPolicy.ext_rows`): the graphs run the subset head's
    extension rows only for `ext` gathered rows that hold more than 8 cards
    (`pick_ext(0, N)` = N // 8). A batch with more such rows than that (Painted
    Deck / Paint Brush mixes hold 25-35%) replays a second set of graphs with the
    dense head, captured lazily the first time a bucket needs it (a Red run never
    pays for them). `ext=None` captures dense graphs only.

    __call__(obs_np, mask_np) -> dict as policy.act (views of static output
    buffers, overwritten by the next call).
    """

    def __init__(self, policy: "BalatroPolicy", obs_np: dict, mask_np: dict,
                 amp_dtype=None, greedy: bool = False, buckets=None, ext="auto"):
        dev = next(policy.parameters()).device
        assert dev.type == "cuda"
        self.policy, self.greedy, self.amp_dtype = policy, greedy, amp_dtype
        n_rows = np.asarray(obs_np["hand"]).shape[0]
        self.ext = pick_ext(0, n_rows) if ext == "auto" else ext
        self.buckets = tuple(sorted(policy.k_buckets if buckets is None else buckets))
        assert self.buckets[-1] >= policy.n_tokens, "largest bucket must hold all tokens"
        self.batch = StaticBatch(obs_np, mask_np, dev)
        self.batch.load(obs_np, mask_np)
        torch.cuda.synchronize()
        # All buckets share one memory pool (they are replayed one at a time and
        # their outputs are separate allocations), ~len(buckets)x less VRAM.
        self._pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[int, tuple] = {}
        self.dense_graphs: dict[int, tuple] = {}   # lazily captured (see `_dense`)
        for k in self.buckets:
            self.graphs[k] = self._capture(k)
        self.last_k = self.buckets[-1]
        self.n_dense_steps = 0

    def _run(self, k, ext=-1):
        with torch.autocast("cuda", dtype=self.amp_dtype,
                            enabled=self.amp_dtype is not None,
                            cache_enabled=False), self.policy.with_ext(
                                self.ext if ext == -1 else ext):
            return self.policy.act_packed(self.batch.obs, self.batch.masks,
                                          self.greedy, k_tokens=k)

    def _capture(self, k, ext=-1):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):               # warm-up (allocator, cublas)
            for _ in range(3):
                self._run(k, ext)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, pool=self._pool):
            ip, fp = self._run(k, ext)
        return g, ip, fp

    def _dense(self, k):
        """The dense-head graph of bucket k, captured on first use on whatever
        is in .batch (the warm-up draws a few samples from the graph RNG; no env
        or weight state is touched)."""
        if k not in self.dense_graphs:
            with torch.no_grad():
                self.dense_graphs[k] = self._capture(k, None)
        return self.dense_graphs[k]

    def replay(self, k: int | None = None, dense: bool = False):
        """Replay bucket k (default: the largest, always exact) on whatever is
        currently in .batch. dense: the dense-head graph (exact for any number
        of rows holding more than 8 cards; with `ext=None` every graph is one)."""
        k = self.buckets[-1] if k is None else k
        if dense and self.ext is not None:
            g, ip, fp = self._dense(k)
        else:
            g, ip, fp = self.graphs[k]
        g.replay()
        self.last_k = k
        return unpack_act(ip, fp)

    def __call__(self, obs_np: dict, mask_np: dict):
        k = pick_k(int(token_counts_np(obs_np).max()), self.policy.k_buckets)
        k = next(b for b in self.buckets if b >= k)
        self.batch.load(obs_np, mask_np)
        if self.ext is not None and needy_count_np(obs_np) > self.ext:
            # more rows with > 8 cards than the gather holds: the dense-head graph
            self.n_dense_steps += 1
            return self.replay(k, dense=True)
        return self.replay(k)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    pol = BalatroPolicy()
    print(f"BalatroPolicy parameters: {count_params(pol):,}")
