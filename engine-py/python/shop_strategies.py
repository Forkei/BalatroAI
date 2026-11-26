"""Written shop strategies on top of a net (docs/SHOP_STRATEGY_PROBE.md).

The net plays everything; at every SHOP-state decision a named strategy may
change what it does, in two ways:

* veto (a forbid rule): if the net's chosen shop action is one the rule
  forbids, the lane's mask is narrowed to the allowed actions and the NET picks
  again among them (a second forward on those lanes only). When the net's
  choice is allowed nothing changes, so a veto rule never touches a decision it
  does not forbid. Greedy argmax over the narrowed mask is exactly what the net
  would have played had the forbidden actions been illegal.
* force (a buy / sell / reroll rule): the rule's action replaces the net's.
  Every forced action is legal under the lane's masks (checked here, and the
  env would refuse anything else).

Fairness: a rule reads only the observation and the legal-action masks of its
lane (the packed host buffers the net itself receives), never the seed, the
engine state, hidden cards or future shops.

Joker classes come from the game's own card texts
(vendor/balatro_src/localization/en-us.lua, `descriptions.Joker`):
  XMULT     a `{X:mult}` / `{X:red}` term in the text (35 jokers, fixed and
            conditional multipliers, the scaling ones included),
  RETRIGGER the word "retrigger" (6),
  COPIER    Blueprint, Brainstorm ("copies the ability"),
  STRONG    = XMULT | RETRIGGER | COPIER (43),
  FLAT      a `{C:mult}+` / `{C:chips}+` / `{C:red}+` adder or "Adds ... to Mult" in
            the text, minus STRONG (56: the +chips / +mult jokers, Misprint).
`derive_classes()` re-derives them from the Lua file and `--check-classes`
asserts they equal the constants below.

Strategies (each a set of rules; parameters in `PARAMS`):
  none        nothing fires (the control; the census logger can ride on it)
  mult        buy an offered STRONG joker whenever affordable; with the slots
              full, sell the weakest non-STRONG joker first (FLAT first, lowest
              sell value) when that makes it affordable
  bank        until a STRONG joker is held (and from ante `bank_from_ante`), veto
              any other spend (buy, buy-and-use, pack, reroll) that leaves the
              money below `reserve` (default: the interest cap)
  hunt        no STRONG joker held, none on offer, money - reroll cost >=
              `hunt_floor`: replace a non-STRONG joker buy or leaving the shop by
              a reroll
  nodetour    veto the buys listed in `nodetour_keys`
  keep        veto the net's selling of a STRONG joker (in every state: it may sell
              during a round too)
  expert      the expert crate's own shop decisions (`expert_actions(kinds=
              ["shop"])`) replace the net's in the shop
  combinations: names joined with '+', e.g. "mult+bank+hunt".
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

import balatro_env as be
import packed as P

SPEC = be.env_spec()
_OF, _OI, _MB = P.PACKED["obs_f"], P.PACKED["obs_i"], P.PACKED["mask_b"]
CAT = list(be.catalog_keys())

A_SELECT, A_SELL_J, A_BUY, A_BUY_USE, A_REROLL, A_OPEN, A_PICK, A_END = 0, 4, 8, 9, 10, 11, 12, 15
G_STATE, G_ANTE, G_WIN_ANTE, G_DOLLARS, G_BANKRUPT_AT, G_INTEREST_CAP = 0, 17, 20, 21, 22, 24
G_JOKER_SLOTS, G_JOKER_COUNT, G_REROLL_COST, G_FREE_REROLLS, G_MOST_PLAYED = 30, 31, 37, 38, 240
ST_BLIND_SELECT, ST_SHOP = 0, 3
S_PRESENT, S_KIND, S_COST = 0, 1, 6         # spec.rs; kind one-hot: joker, consumable, card, voucher, pack
J_PRESENT, J_SELL = 0, 2
N_SHOP_CARDS = SPEC["MAX_SHOP_CARDS"]       # rows 0..5 cards, 6 voucher, 7..8 packs
HAND_TYPES = ["Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind", "Full House",
              "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card"]   # engine HandType order

XMULT = frozenset("""j_acrobat j_ancient j_baron j_baseball j_blackboard j_bloodstone j_caino j_campfire
 j_card_sharp j_cavendish j_constellation j_drivers_license j_duo j_family j_flower_pot j_glass
 j_hit_the_road j_hologram j_idol j_loyalty_card j_lucky_cat j_madness j_obelisk j_order j_photograph
 j_ramen j_seeing_double j_steel_joker j_stencil j_throwback j_tribe j_triboulet j_trio j_vampire
 j_yorick""".split())
RETRIGGER = frozenset("j_dusk j_hack j_hanging_chad j_mime j_selzer j_sock_and_buskin".split())
COPIER = frozenset(("j_blueprint", "j_brainstorm"))
STRONG = XMULT | RETRIGGER | COPIER
FLAT = frozenset("""j_abstract j_arrowhead j_banner j_blue_joker j_bootstraps j_bull j_castle j_ceremonial
 j_clever j_crafty j_crazy j_devious j_droll j_drunkard j_erosion j_even_steven j_fibonacci j_flash
 j_fortune_teller j_gluttenous_joker j_greedy_joker j_green_joker j_gros_michel j_half j_hiker
 j_ice_cream j_jolly j_joker j_lusty_joker j_mad j_merry_andy j_misprint j_mystic_summit j_odd_todd
 j_onyx_agate j_popcorn j_raised_fist j_red_card j_ride_the_bus j_runner j_scary_face j_scholar
 j_shoot_the_moon j_sly j_smiley j_square j_stone j_stuntman j_supernova j_swashbuckler j_trousers
 j_walkie_talkie j_wee j_wily j_wrathful_joker j_zany""".split())


def derive_classes(lua_path: str | Path) -> dict:
    """The classes above, re-derived from the game's English card texts."""
    src = Path(lua_path).read_text(encoding="utf-8")
    blocks = re.findall(r'\n\s*(j_[a-z0-9_]+)=\{\s*name="[^"]*",\s*text=\{(.*?)\},\s*\}', src, re.S)
    out = {"XMULT": set(), "RETRIGGER": set(), "COPIER": set(), "FLAT": set()}
    for key, body in blocks:
        t = " ".join(re.findall(r'"([^"]*)"', body))
        if re.search(r"\{X:(red|mult)", t):
            out["XMULT"].add(key)
        if re.search(r"[Rr]etrigger", t):
            out["RETRIGGER"].add(key)
        if re.search(r"[Cc]opies (the )?ability", t):
            out["COPIER"].add(key)
    strong = out["XMULT"] | out["RETRIGGER"] | out["COPIER"]
    for key, body in blocks:
        t = " ".join(re.findall(r'"([^"]*)"', body))
        if key in strong:
            continue
        # j_misprint's text is generated at runtime (random +0..23 Mult): an adder
        if re.search(r"\{C:(mult|chips|red)[^}]*\}\s*\+", t) or re.search(r"^Adds .*(Mult|Chips)", t) \
                or key == "j_misprint":
            out["FLAT"].add(key)
    out["n_jokers"] = len(blocks)
    return out


def check_classes(lua_path: str | Path) -> None:
    d = derive_classes(lua_path)
    for name, const in (("XMULT", XMULT), ("RETRIGGER", RETRIGGER), ("COPIER", COPIER), ("FLAT", FLAT)):
        assert d[name] == set(const), (name, sorted(d[name] ^ set(const)))
    assert d["n_jokers"] == 150


# ---------------------------------------------------------------------------
# decoding the packed host buffers (what the net receives)
# ---------------------------------------------------------------------------

def _unl2(x):
    """Inverse of spec::l2 (sign(x) * log2(1 + |x|))."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * (np.exp2(np.abs(x)) - 1.0)


def _f(arrays, name):
    fs = _OF[name]
    return arrays["obs_f"][:, fs["offset"]:fs["offset"] + fs["len"]].reshape(-1, *fs["shape"])


def _i(arrays, name):
    fs = _OI[name]
    return arrays["obs_i"][:, fs["offset"]:fs["offset"] + fs["len"]]


def _m(arrays, name):
    fs = _MB[name]
    return arrays["mask_b"][:, fs["offset"]:fs["offset"] + fs["len"]]


class View:
    """Per-lane public shop facts decoded from the packed buffers (numpy, all lanes)."""

    def __init__(self, arrays):
        g = _f(arrays, "global")
        self.state = g[:, G_STATE:G_STATE + 6].argmax(1)
        self.ante = np.rint(g[:, G_ANTE] * g[:, G_WIN_ANTE] * 8).astype(int)
        self.dollars = np.rint(_unl2(g[:, G_DOLLARS])).astype(int)
        self.bankrupt_at = np.rint(_unl2(g[:, G_BANKRUPT_AT])).astype(int)
        self.cap = np.rint(g[:, G_INTEREST_CAP] * 25).astype(int)
        self.reroll_cost = np.where(g[:, G_FREE_REROLLS] > 0, 0, np.rint(_unl2(g[:, G_REROLL_COST]))).astype(int)
        self.slots = np.rint(g[:, G_JOKER_SLOTS] * 10).astype(int)
        self.n_jok = np.rint(g[:, G_JOKER_COUNT] * 10).astype(int)
        self.most_played = g[:, G_MOST_PLAYED:G_MOST_PLAYED + 12].argmax(1)
        self.most_played_any = g[:, G_MOST_PLAYED:G_MOST_PLAYED + 12].max(1) > 0.5
        jf = _f(arrays, "jokers")
        self.j_present = jf[:, :, J_PRESENT] > 0.5
        self.j_sell = np.rint(_unl2(jf[:, :, J_SELL])).astype(int)
        self.j_id = _i(arrays, "jokers_id")
        self.j_sellable = _m(arrays, "joker_mask").astype(bool)
        sf = _f(arrays, "shop")
        self.s_present = sf[:, :, S_PRESENT] > 0.5
        self.s_kind = np.where(self.s_present, sf[:, :, S_KIND:S_KIND + 5].argmax(2), -1)
        self.s_cost = np.rint(_unl2(sf[:, :, S_COST])).astype(int)
        self.s_id = _i(arrays, "shop_id")
        self.s_x = _f(arrays, "shop_x")
        self.buy = _m(arrays, "shop_mask").astype(bool)
        self.buy_use = _m(arrays, "shop_buy_and_use_mask").astype(bool)
        self.open = _m(arrays, "pack_open_mask").astype(bool)
        self.types = _m(arrays, "action_type_mask").astype(bool)

    def key(self, cid) -> str:
        return CAT[int(cid)] if 0 <= int(cid) < len(CAT) else ""

    def held_keys(self, i) -> list[str]:
        return [self.key(c) for c, p in zip(self.j_id[i], self.j_present[i]) if p]

    def n_strong(self, i) -> int:
        return sum(k in STRONG for k in self.held_keys(i))

    def joker_offers(self, i):
        """(row, key, cost) of the joker rows on offer."""
        return [(r, self.key(self.s_id[i, r]), int(self.s_cost[i, r]))
                for r in range(N_SHOP_CARDS) if self.s_present[i, r] and self.s_kind[i, r] == 0]

    def weakest_sellable(self, i, strong):
        """Slot of the weakest sellable joker outside `strong`: FLAT first, then the lowest
        sell value, then the leftmost. None when there is none."""
        best = None
        for s in range(len(self.j_id[i])):
            if not (self.j_present[i, s] and self.j_sellable[i, s]):
                continue
            k = self.key(self.j_id[i, s])
            if k in strong:
                continue
            rank = (0 if k in FLAT else 1, int(self.j_sell[i, s]), s)
            if best is None or rank < best[0]:
                best = (rank, s)
        return None if best is None else best[1]

    def spend_price(self, i, a_type, ptr) -> int | None:
        """Dollar price of a spending shop action, None if it is not one."""
        if a_type in (A_BUY, A_BUY_USE) and 0 <= ptr < len(self.s_cost[i]):
            return int(self.s_cost[i, ptr])
        if a_type == A_OPEN and 0 <= ptr < 2:
            return int(self.s_cost[i, 7 + ptr])
        if a_type == A_REROLL:
            return int(self.reroll_cost[i])
        return None


# ---------------------------------------------------------------------------
# the strategy object evalkit.run_panel drives
# ---------------------------------------------------------------------------

PARAMS = dict(
    strong=sorted(STRONG),      # the class "mult" buys and "bank" / "hunt" wait for
    sell_for_room=True,         # mult: sell a non-STRONG joker to make room
    sell_choice="lowest",       # which one: "lowest" = FLAT first, lowest sell value; "net" = the net picks
                                #   among the non-STRONG jokers whose sale makes the buy affordable
    skip_stickers=[],           # mult: never force an offer with these stickers (eternal / perishable / rental)
    reserve=-1,                 # bank: money floor; -1 = the lane's interest cap
    bank_from_ante=1,           # bank: active from this ante on
    bank_until=1,               # bank / hunt: active while fewer than this many STRONG jokers are held
    hunt_floor=-1,              # hunt: reroll while money - reroll cost >= this; -1 = the interest cap
    hunt_from_ante=1,
    nodetour_keys=[],           # nodetour: keys never bought (shop rows)
    veto_mode="replan",         # "replan": veto only a forbidden choice, the net re-picks; "premask": narrow
                                #   the masks before the net acts (the validation of "replan"; no firing counts)
)
RULE_NAMES = ("buy_strong", "sell_room", "bank_veto", "hunt_reroll", "nodetour_veto", "expert", "keep_veto")
STICKER_COL = {"eternal": 0, "perishable": 1, "rental": 2}


class ShopStrategy:
    """Named strategy; `before`/`after` are evalkit.run_panel's hooks.

    Per lane it also keeps the build fingerprint of the current game: STRONG
    jokers held at the first BlindSelect of ante 4 (-1 = never reached), STRONG
    held at the last step, the most played hand, and the count of each rule's
    firings. `row_extra(i)` returns them for the finished game in lane i."""

    def __init__(self, name: str = "none", params: dict | None = None, census: str | Path | None = None):
        self.name = name
        self.parts = set() if name in ("", "none") else set(name.split("+"))
        unknown = self.parts - {"mult", "bank", "hunt", "nodetour", "expert", "keep"}
        if unknown:
            raise ValueError(f"unknown strategy parts {sorted(unknown)}")
        self.p = dict(PARAMS)
        self.p.update(params or {})
        self.strong = frozenset(self.p["strong"])
        self.nodetour = frozenset(self.p["nodetour_keys"])
        self.n = 0
        self.census_path = Path(census) if census else None
        self._census_rows: list[dict] = []
        self._ante_rows: list[dict] = []

    # -- lane bookkeeping ---------------------------------------------------
    def reset_chunk(self, n: int, seeds: list[str]):
        self.n = n
        self.seeds = list(seeds)
        self.fires = np.zeros((n, len(RULE_NAMES)), dtype=np.int64)
        self.strong_a4 = np.full(n, -1, dtype=np.int64)
        self.strong_end = np.zeros(n, dtype=np.int64)
        self.top_hand = np.full(n, -1, dtype=np.int64)
        self.last_ante_logged = np.zeros(n, dtype=np.int64)
        self.visit = np.zeros(n, dtype=np.int64)
        self.prev_state = np.full(n, -1, dtype=np.int64)
        self.step_no = np.zeros(n, dtype=np.int64)
        self._pending_veto = None

    def row_extra(self, i) -> dict:
        d = {f"f_{r}": int(self.fires[i, k]) for k, r in enumerate(RULE_NAMES)}
        d.update(strong_a4=int(self.strong_a4[i]), strong_end=int(self.strong_end[i]),
                 top_hand=HAND_TYPES[self.top_hand[i]] if self.top_hand[i] >= 0 else "")
        return d

    # -- the two hooks ------------------------------------------------------
    def observe(self, arrays, active):
        """Fingerprint + census bookkeeping on the state the net is about to act in."""
        v = View(arrays)
        self.v = v
        for i in np.nonzero(active)[0]:
            ns = v.n_strong(i)
            self.strong_end[i] = ns
            if v.most_played_any[i]:
                self.top_hand[i] = v.most_played[i]
            if v.state[i] == ST_BLIND_SELECT and v.ante[i] > self.last_ante_logged[i]:
                self.last_ante_logged[i] = v.ante[i]
                if v.ante[i] == 4 and self.strong_a4[i] < 0:
                    self.strong_a4[i] = ns
                if self.census_path:
                    self._ante_rows.append(dict(seed=self.seeds[i], ante=int(v.ante[i]), dollars=int(v.dollars[i]),
                                                n_jokers=int(v.n_jok[i]), slots=int(v.slots[i]), n_strong=ns,
                                                jokers="|".join(v.held_keys(i))))
            if v.state[i] == ST_SHOP and self.prev_state[i] != ST_SHOP:
                self.visit[i] += 1
            self.prev_state[i] = v.state[i]
            self.step_no[i] += 1
        return v

    def before(self, arrays, active):
        """Called before the net acts. In veto_mode "replan" nothing is changed here
        (vetoes are applied after the net's first choice, see `after`); in "premask"
        the forbidden actions are removed from the host masks the net then reads."""
        v = self.observe(arrays, active)
        if self.p["veto_mode"] == "premask" and self.parts & {"bank", "nodetour", "keep"}:
            for i in np.nonzero(active)[0]:
                kp, nd, bk = self.forbidden(v, i)
                if kp or nd or bk:
                    self._narrow(arrays["mask_b"][i], kp + nd + bk)

    def forbidden(self, v: View, i: int) -> tuple[list, list, list]:
        """(keep, nodetour, bank): the (a_type, ptr) pairs each veto rule forbids in
        lane i (ptr -1 = every ptr of that type). `keep` acts in every state (the net
        may sell a joker during a round too); the others only in the shop."""
        kp: list[tuple[int, int]] = []
        nd: list[tuple[int, int]] = []
        out: list[tuple[int, int]] = []
        if "keep" in self.parts:
            kp = [(A_SELL_J, s) for s in range(len(v.j_id[i]))
                  if v.j_present[i, s] and v.key(v.j_id[i, s]) in self.strong]
        if v.state[i] != ST_SHOP:
            return kp, nd, out
        if "nodetour" in self.parts and self.nodetour:
            for r in range(len(v.s_id[i])):
                if v.s_present[i, r] and v.key(v.s_id[i, r]) in self.nodetour:
                    nd += [(A_BUY, r), (A_BUY_USE, r)] if r < 7 else [(A_OPEN, r - 7)]
        if "bank" in self.parts and v.n_strong(i) < self.p["bank_until"] and v.ante[i] >= self.p["bank_from_ante"]:
            floor = v.cap[i] if self.p["reserve"] < 0 else self.p["reserve"]
            d = v.dollars[i]
            for r in range(len(v.s_id[i])):
                if not v.s_present[i, r]:
                    continue
                strong_joker = v.s_kind[i, r] == 0 and v.key(v.s_id[i, r]) in self.strong
                if not strong_joker and d - v.s_cost[i, r] < floor:
                    out += [(A_BUY, r), (A_BUY_USE, r)] if r < 7 else [(A_OPEN, r - 7)]
            if d - v.reroll_cost[i] < floor:
                out.append((A_REROLL, -1))
        return kp, nd, out

    def forced(self, v: View, i: int, net_type: int, net_ptr: int):
        """(a_type, ptr, rule index) the force rules want in lane i, or None."""
        if v.state[i] != ST_SHOP:
            return None
        if "mult" in self.parts:
            best = None
            for r, k, c in v.joker_offers(i):
                if k not in self.strong:
                    continue
                if any(v.s_x[i, r, STICKER_COL[s]] > 0.5 for s in self.p["skip_stickers"]):
                    continue
                pri = (0 if k in COPIER else 1 if k in XMULT else 2, c, r)
                if best is None or pri < best[0]:
                    best = (pri, r, c)
            if best is not None:
                _, r, c = best
                if v.buy[i, r]:
                    return (A_BUY, r, 0)
                full = v.n_jok[i] >= v.slots[i]
                if full and self.p["sell_for_room"] and v.types[i, A_SELL_J]:
                    if self.p["sell_choice"] == "net":
                        cands = [s for s in range(len(v.j_id[i])) if v.j_present[i, s] and v.j_sellable[i, s]
                                 and v.key(v.j_id[i, s]) not in self.strong
                                 and v.dollars[i] + v.j_sell[i, s] - c >= v.bankrupt_at[i]]
                        if cands:
                            self._sell_cands[i] = cands
                            return (A_SELL_J, -2, 1)
                    else:
                        s = v.weakest_sellable(i, self.strong)
                        if s is not None and v.dollars[i] + v.j_sell[i, s] - c >= v.bankrupt_at[i]:
                            return (A_SELL_J, s, 1)
        if "hunt" in self.parts and v.n_strong(i) < self.p["bank_until"] and v.ante[i] >= self.p["hunt_from_ante"]:
            floor = v.cap[i] if self.p["hunt_floor"] < 0 else self.p["hunt_floor"]
            offered = any(k in self.strong for _, k, _ in v.joker_offers(i))
            net_filler = (net_type == A_BUY and 0 <= net_ptr < N_SHOP_CARDS and v.s_kind[i, net_ptr] == 0
                          and v.key(v.s_id[i, net_ptr]) not in self.strong)
            if not offered and (net_filler or net_type == A_END) and v.types[i, A_REROLL] \
                    and v.dollars[i] - v.reroll_cost[i] >= floor:
                return (A_REROLL, -1, 3)
        return None

    def after(self, arrays, ip, active, replan, vec=None):
        """Apply the vetoes and the force rules to the net's packed actions `ip` (numpy,
        modified in place). `replan(lanes, mask_b)` re-runs the net on those lanes with
        the given mask rows and returns their packed actions."""
        from policy import IP_PTR, IP_SUB, IP_TGT, IP_TYPE, IP_NTGT, MAX_TGT
        v = self.v
        lanes = [i for i in np.nonzero(active)[0] if v.state[i] == ST_SHOP]
        if self.census_path:
            for i in lanes:
                self._census(v, i, int(ip[i, IP_TYPE]), int(ip[i, IP_PTR]))
        if not self.parts:
            return ip
        # 1. vetoes: re-plan the lanes whose choice is forbidden
        veto_lanes, veto_mask = [], []
        if self.parts & {"bank", "nodetour", "keep"} and self.p["veto_mode"] == "replan":
            hit = lambda lst, t, p: any(ft == t and (fp < 0 or fp == p) for ft, fp in lst)  # noqa: E731
            for i in (np.nonzero(active)[0] if "keep" in self.parts else lanes):
                kp, nd, bk = self.forbidden(v, i)
                fb = kp + nd + bk
                if not fb:
                    continue
                t, p = int(ip[i, IP_TYPE]), int(ip[i, IP_PTR])
                if not hit(fb, t, p):
                    continue
                row = arrays["mask_b"][i].copy()
                self._narrow(row, fb)
                veto_lanes.append(i)
                veto_mask.append(row)
                self.fires[i, 6 if hit(kp, t, p) else 4 if hit(nd, t, p) else 2] += 1
            if veto_lanes:
                new = replan(veto_lanes, np.stack(veto_mask))
                for k, i in enumerate(veto_lanes):
                    ip[i] = new[k]
        if not lanes:
            return ip
        # 2. the expert's shop decision
        if "expert" in self.parts and vec is not None:
            act_lanes = np.zeros(len(active), dtype=np.uint8)
            act_lanes[lanes] = 1
            ex = vec.expert_actions(None, ["shop"], act_lanes)
            for i in lanes:
                if ex["answered"][i]:
                    ip[i, IP_TYPE] = ex["a_type"][i]
                    ip[i, IP_SUB] = ex["a_sub"][i]
                    ip[i, IP_PTR] = ex["a_ptr"][i]
                    ip[i, IP_NTGT] = ex["a_ntgt"][i]
                    ip[i, IP_TGT:IP_TGT + MAX_TGT] = ex["a_tgt"][i * MAX_TGT:(i + 1) * MAX_TGT] \
                        if ex["a_tgt"].ndim == 1 else ex["a_tgt"][i]
                    self.fires[i, 5] += 1
        # 3. force rules
        if self.parts & {"mult", "hunt"}:
            self._sell_cands = {}
            net_sell = []
            for i in lanes:
                f = self.forced(v, i, int(ip[i, IP_TYPE]), int(ip[i, IP_PTR]))
                if f is None:
                    continue
                t, p, rule = f
                if p == -2:                     # a sale the net chooses among the candidates
                    if not (int(ip[i, IP_TYPE]) == A_SELL_J and int(ip[i, IP_PTR]) in self._sell_cands[i]):
                        net_sell.append(i)
                    continue
                if int(ip[i, IP_TYPE]) == t and (p < 0 or int(ip[i, IP_PTR]) == p):
                    continue                    # the net does it anyway: not a firing
                assert v.types[i, t], (t, p)
                if t == A_BUY:
                    assert v.buy[i, p]
                if t == A_SELL_J:
                    assert v.j_sellable[i, p]
                ip[i, IP_TYPE] = t
                ip[i, IP_SUB] = -1
                ip[i, IP_PTR] = p
                ip[i, IP_NTGT] = 0
                ip[i, IP_TGT:IP_TGT + MAX_TGT] = -1
                self.fires[i, rule] += 1
            if net_sell:
                mtype, mj = _MB["action_type_mask"], _MB["joker_mask"]
                rows = []
                for i in net_sell:
                    row = arrays["mask_b"][i].copy()
                    row[mtype["offset"]:mtype["offset"] + mtype["len"]] = 0
                    row[mtype["offset"] + A_SELL_J] = 1
                    row[mj["offset"]:mj["offset"] + mj["len"]] = 0
                    for s_ in self._sell_cands[i]:
                        row[mj["offset"] + s_] = 1
                    rows.append(row)
                new = replan(net_sell, np.stack(rows))
                for k, i in enumerate(net_sell):
                    assert int(new[k, IP_TYPE]) == A_SELL_J and int(new[k, IP_PTR]) in self._sell_cands[i]
                    ip[i] = new[k]
                    self.fires[i, 1] += 1
        return ip

    @staticmethod
    def _narrow(row, fb):
        """Remove the (a_type, ptr) pairs `fb` from one lane's packed mask row, in place."""
        mtype = _MB["action_type_mask"]["offset"]
        for ft, fp in fb:
            if ft in (A_BUY, A_BUY_USE, A_OPEN, A_SELL_J):
                name = {A_BUY: "shop_mask", A_BUY_USE: "shop_buy_and_use_mask", A_OPEN: "pack_open_mask",
                        A_SELL_J: "joker_mask"}[ft]
                off = _MB[name]["offset"]
                row[off + fp] = 0
                if not row[off:off + _MB[name]["len"]].any():
                    row[mtype + ft] = 0
            else:
                row[mtype + ft] = 0

    # -- census (step 2: what the net's shops look like) ---------------------
    def _census(self, v: View, i: int, t: int, p: int):
        offers = []
        for r, k, c in v.joker_offers(i):
            st = "".join(s[0] for s, col in STICKER_COL.items() if v.s_x[i, r, col] > 0.5)
            offers.append(f"{r}:{k}:{c}:{st}:{int(v.buy[i, r])}")
        other = []
        for r in range(len(v.s_id[i])):
            if v.s_present[i, r] and v.s_kind[i, r] != 0:
                other.append(f"{r}:{v.key(v.s_id[i, r])}:{int(v.s_cost[i, r])}")
        bought = ""
        if t in (A_BUY, A_BUY_USE) and 0 <= p < len(v.s_id[i]):
            bought = v.key(v.s_id[i, p])
        elif t == A_SELL_J and 0 <= p < len(v.j_id[i]):
            bought = "sell:" + v.key(v.j_id[i, p])
        elif t == A_OPEN and 0 <= p < 2:
            bought = v.key(v.s_id[i, 7 + p])
        ws = v.weakest_sellable(i, self.strong)
        self._census_rows.append(dict(
            seed=self.seeds[i], visit=int(self.visit[i]), ante=int(v.ante[i]), dollars=int(v.dollars[i]),
            cap=int(v.cap[i]), bankrupt_at=int(v.bankrupt_at[i]), reroll_cost=int(v.reroll_cost[i]),
            n_jokers=int(v.n_jok[i]), slots=int(v.slots[i]), jokers="|".join(v.held_keys(i)),
            weakest_sell=int(v.j_sell[i, ws]) if ws is not None else -1,
            offers="|".join(offers), other="|".join(other), a_type=t, a_ptr=p, item=bought,
            reroll_legal=int(v.types[i, A_REROLL])))

    def flush_census(self, append: bool = False):
        if not self.census_path:
            return
        for path, rows in ((self.census_path, self._census_rows),
                           (self.census_path.with_name(self.census_path.stem + "_ante.csv"), self._ante_rows)):
            if not rows:
                continue
            new = not (append and path.exists())
            with open(path, "w" if new else "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                if new:
                    w.writeheader()
                w.writerows(rows)
        self._census_rows, self._ante_rows = [], []


def parse_params(text: str) -> dict:
    """--shop-params: a JSON object or a path to one."""
    if not text:
        return {}
    p = Path(text)
    return json.loads(p.read_text() if p.is_file() else text)


if __name__ == "__main__":
    import sys
    lua = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2] /
                                                     "vendor/balatro_src/localization/en-us.lua")
    check_classes(lua)
    print(f"classes match {lua}: XMULT {len(XMULT)}, RETRIGGER {len(RETRIGGER)}, COPIER {len(COPIER)}, "
          f"STRONG {len(STRONG)}, FLAT {len(FLAT)}")
