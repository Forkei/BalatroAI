"""Run autopsy: what a policy holds, earns, buys and scores at every blind and shop.

Plays a checkpoint with exactly the evalkit greedy loop (packed vector env,
obs_version 4, auto_order, guard-moves 2, unlock random, deck red) and writes
four files per (checkpoint, stake, seed set):

  runs.csv    one row per seed
  blinds.csv  one row per blind reached (cleared / lost / skipped)
  shops.csv   one row per shop visit
  report.txt  aggregate tables T1..T9 (+ validation block)

How state is captured (docs in `STATE` below): the packed env that drives the
policy cannot export joker keys / exact scores, so a SHADOW dict-API vector env
(same config, same seeds, same actions, translated with policy.actions_to_dicts)
runs in lockstep. Its `info` dicts give exact dollars / chips / blind chips /
last_play scores, its obs dicts give the joker keys, editions, stickers, hand
levels, shop rows. Every step the shadow's observation is compared with the
packed env's (jokers, hand, shop, global ...) and every decoded scalar with its
info value; any divergence is counted and reported (lockstep_ok in runs.csv).

CLI
  autopsy.py --ckpt CK --stake S --panel SOLVE --n N [--first 0] --out-dir DIR
             [--threads T] [--vram-fraction F] [--chunk C] [--baseline CSV]
  autopsy.py --report DIR [--baseline CSV]       rebuild report.txt from the CSVs
  autopsy.py --compare DIR_A DIR_B ...           by-ante tables side by side
  autopsy.py --validate --ckpt CK --out-dir DIR  validation 1+2 (evalkit and single-env replay)

Columns obtained by derivation rather than read off the engine are labelled in
report.txt ("DERIVED"). Nothing is approximated silently.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ---------------------------------------------------------------------------
# Static layout (engine-py/src/spec.rs); sanity-checked against env_spec()
# ---------------------------------------------------------------------------
G_STATE, G_BLIND_ON_DECK = 0, 6
G_DOLLARS = 21
G_INTEREST_AMOUNT, G_INTEREST_CAP = 23, 24
G_HAND_SIZE, G_JOKER_SLOTS = 28, 30
G_DECK_LEN = 35
G_HAND_LEVELS, G_HAND_LEVELS_STRIDE = 57, 6
G_TAGS, G_TAG_SMALL, G_TAG_BIG = 161, 185, 209
G_ROUND_EVAL_DOLLARS = 267
GID_BOSS, GID_BLIND = 0, 1
J_PRESENT, J_ED, J_ETERNAL, J_PERISH, J_RENTAL, J_DEBUFF, J_PERISH_TALLY = 0, 3, 4, 5, 6, 7, 15
S_PRESENT, S_KIND, S_COST, S_ED = 0, 1, 6, 7
CO_PRESENT = 0
RENTAL_RATE = 3  # engine game.rs RENTAL_RATE; vendor game.lua rental_rate = 3
SHOP_PACK_ROW0 = 7
A_SELECT, A_SKIP, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE_C, A_MOVE_J, A_BUY, A_BUY_USE, \
    A_REROLL, A_OPEN_PACK, A_PICK, A_SKIP_PACK, A_CASH_OUT, A_END_SHOP = range(16)
SHOP_KINDS = ["joker", "consumable", "card", "voucher", "pack"]
HAND_NAMES = ["Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
              "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card"]
ED_SUFFIX = ["", "foil", "holo", "poly", "neg"]
BLIND_KINDS = ["small", "big", "boss"]

RUN_COLS = ["seed", "stake", "won", "final_ante", "blinds_cleared", "last_blind", "steps",
            "truncated", "lockstep_ok", "blind_rows_cleared"]
BLIND_COLS = [
    "seed", "stake", "row", "ante", "kind", "blind_key", "outcome", "skip_tag", "requirement",
    "req_derived", "dollars_at_start", "n_pre_actions", "pre_action_dollars", "n_jokers", "joker_slots", "jokers",
    "n_rental", "n_perishable", "n_eternal", "n_dead", "n_consumables", "hand_size", "hands",
    "discards", "deck_size", "top_hand_level", "top_hand", "plays", "discards_used",
    "total_score", "best_play_score", "score_over_req", "top_played_hand", "plays_by_type",
    "score_by_type", "dollars_at_roundeval", "rent_paid", "interest_earned", "payout_total",
    "payout_pred", "shop_entry_bonus", "roundeval_other_dollars", "tags_held", "dollars_after_cashout", "dollars_after_skip"]
SHOP_COLS = [
    "seed", "stake", "ante", "after_kind", "dollars_in", "dollars_out", "n_actions", "rerolls",
    "jokers_bought", "jokers_sold", "packs_opened", "vouchers_bought", "consumables_bought",
    "consumables_used", "spend_jokers", "spend_packs", "spend_vouchers", "spend_rerolls",
    "spend_consumables", "spend_cards", "sell_income", "dollars_other", "jokers_gained_other",
    "jokers_lost_other", "jokers_sold_outside", "joker_offers", "offered_eternal", "offered_perishable", "offered_rental",
    "jokers_out", "joker_slots", "free_slot_at_exit", "cost_mismatch"]


def _l2inv(v: float) -> float:
    """Inverse of spec::l2 (sign * log2(1+|x|))."""
    return math.copysign(2.0 ** abs(v) - 1.0, v) if v else 0.0


# ---------------------------------------------------------------------------
# Decoding helpers
# ---------------------------------------------------------------------------
class Decoder:
    def __init__(self):
        import balatro_env as be
        self.be = be
        self.cat = list(be.catalog_keys())          # id -> key (0 = padding)
        self.tags = list(be.tag_keys())
        self.blinds = list(be.blind_keys())         # blind id is 1-based
        sp = be.env_spec()
        assert sp["GLOBAL_LEN"] == 359 and sp["F_JOKER"] == 16 and sp["F_SHOP"] == 14, "spec drift"
        assert sp["G_DECK_ID"] == 344 and sp["N_SHOP"] == 9 and sp["MAX_JOKERS"] == 10
        assert sp["SHOP_PACK_ROW0"] == SHOP_PACK_ROW0

    def joker_tokens(self, ids_row, feat_row):
        """List of (token, flags dict) for the held jokers of one lane."""
        out = []
        for s in range(ids_row.shape[0]):
            if feat_row[s, J_PRESENT] < 0.5:
                continue
            key = self.cat[int(ids_row[s])]
            ed = int(round(float(feat_row[s, J_ED])))
            et, pe, re = (feat_row[s, J_ETERNAL] > .5, feat_row[s, J_PERISH] > .5, feat_row[s, J_RENTAL] > .5)
            dead = bool(feat_row[s, J_DEBUFF] > .5) or (pe and feat_row[s, J_PERISH_TALLY] < 1e-6)
            tok = key + (":" + ED_SUFFIX[ed] if ed else "") + (":eternal" if et else "") \
                + (":perishable" if pe else "") + (":rental" if re else "") + (":dead" if dead else "")
            out.append((tok, dict(eternal=bool(et), perishable=bool(pe), rental=bool(re), dead=dead)))
        return out

    def offer_token(self, shop_id, shop_f, shop_x, r):
        key = self.cat[int(shop_id[r])]
        ed = int(round(float(shop_f[r, S_ED])))
        x = shop_x[r]
        return key + (":" + ED_SUFFIX[ed] if ed else "") + (":eternal" if x[0] > .5 else "") \
            + (":perishable" if x[1] > .5 else "") + (":rental" if x[2] > .5 else "")


def hand_levels(glob):
    """Return (levels[12], played[12]) decoded from the global vector."""
    lv, pl = [], []
    for i in range(12):
        b = G_HAND_LEVELS + i * G_HAND_LEVELS_STRIDE
        lv.append(int(round(_l2inv(float(glob[b])))))
        pl.append(int(round(_l2inv(float(glob[b + 3])))))
    return lv, pl


class Lane:
    __slots__ = ("seed", "blinds", "shops", "cur", "pending", "shop", "pre_actions", "last_skip",
                 "cleared_rows", "bad", "ver_trace", "actions", "outside_sold", "pre_dollars")

    def __init__(self, seed):
        self.seed = seed
        self.blinds, self.shops = [], []
        self.cur = self.pending = self.shop = self.last_skip = None
        self.pre_actions = 0
        self.pre_dollars = 0
        self.outside_sold = []
        self.cleared_rows = 0
        self.bad = 0
        self.ver_trace = None
        self.actions = None


STATE = __doc__
DEBUG_COST = False


class Autopsy:
    """Event extraction from the shadow env's (info, obs) pairs."""

    def __init__(self, stake: int):
        self.dec = Decoder()
        self.stake = stake
        self.check = collections.Counter()      # decode self-checks (name -> mismatches / counts)

    # -- blind rows ---------------------------------------------------------
    def _new_blind_row(self, L, ib, ob, i, kind_i, outcome):
        d, G = self.dec, ob["global"][i]
        toks = d.joker_tokens(ob["jokers_id"][i], ob["jokers"][i])
        lv, pl = hand_levels(G)
        top = max(range(12), key=lambda k: (lv[k], pl[k], -k))
        row = dict.fromkeys(BLIND_COLS, "")
        row.update(
            seed=L.seed, stake=self.stake, row=len(L.blinds), ante=ib["ante"], kind=BLIND_KINDS[kind_i],
            outcome=outcome, dollars_at_start=int(round(ib["dollars"])), n_pre_actions=L.pre_actions, pre_action_dollars=L.pre_dollars,
            n_jokers=len(toks), joker_slots=int(round(float(G[G_JOKER_SLOTS]) * 10)),
            jokers="|".join(t for t, _ in toks),
            n_rental=sum(f["rental"] for _, f in toks), n_perishable=sum(f["perishable"] for _, f in toks),
            n_eternal=sum(f["eternal"] for _, f in toks), n_dead=int(sum(f["dead"] for _, f in toks)),
            n_consumables=int((ob["consumables"][i][:, CO_PRESENT] > .5).sum()),
            deck_size=int(round(float(G[G_DECK_LEN]) * 52)),
            top_hand_level=lv[top], top_hand=HAND_NAMES[top])
        L.pre_actions = 0
        L.pre_dollars = 0
        L.blinds.append(row)
        return row

    def step(self, L, act, ib, ia, ob, oa, i, done, won, cleared_flag, rent_rate=RENTAL_RATE):
        """Update lane L with one (action, before, after) triple."""
        t = act["type"]
        sb = ib["state"]
        if t == A_SELL_J and not (L.shop is not None and sb in ("Shop", "PackOpen")):
            toks = self.dec.joker_tokens(ob["jokers_id"][i], ob["jokers"][i])
            idx = int(act["index"])
            L.outside_sold.append(toks[idx][0] if idx < len(toks) else "?")
        if sb == "BlindSelect":
            if t in (A_SELECT, A_SKIP):
                G = ob["global"][i]
                kind_i = int(np.argmax(G[G_BLIND_ON_DECK:G_BLIND_ON_DECK + 3]))
                row = self._new_blind_row(L, ib, ob, i, kind_i, "skipped" if t == A_SKIP else "")
                if t == A_SKIP:
                    base = G_TAG_SMALL if kind_i == 0 else G_TAG_BIG
                    ti = int(np.argmax(G[base:base + 24]))
                    row["skip_tag"] = self.dec.tags[ti] if G[base + ti] > .5 else ""
                    row["blind_key"] = "bl_small" if kind_i == 0 else "bl_big"
                    row["dollars_after_skip"] = int(round(ia["dollars"]))
                else:
                    L.cur = row
                    row["blind_key"] = ia.get("blind") or ""
                    row["requirement"] = int(round(ia["blind_chips"])) if ia.get("blind_chips") is not None else ""
                    row["hands"] = ia["hands_left"]
                    row["discards"] = ia["discards_left"]
                    row["hand_size"] = int(round(float(oa["global"][i][G_HAND_SIZE]) * 16))
                    row["_scores"] = []
                    row["_types"] = collections.Counter()
                    row["_tscore"] = collections.Counter()
                    row["plays"] = 0
                    row["discards_used"] = 0
            else:
                L.pre_actions += 1
                L.pre_dollars += int(round(ia["dollars"] - ib["dollars"]))
        elif sb == "SelectingHand":
            row = L.cur
            if row is None:
                L.bad += 1
                return
            if t == A_PLAY:
                lp = ia.get("last_play")
                row["plays"] += 1
                if lp is not None:
                    sc = float(lp["score"])
                    row["_scores"].append(sc)
                    row["_types"][lp["hand"]] += 1
                    row["_tscore"][lp["hand"]] += sc
                else:
                    L.bad += 1
            elif t == A_DISCARD:
                row["discards_used"] += 1
            cleared = bool(won) if done else bool(cleared_flag)
            if cleared:
                row["outcome"] = "cleared"
                L.cleared_rows += 1
                self._finish_play_stats(row)
                if not done:
                    d = float(ia["dollars"])
                    row["dollars_at_roundeval"] = int(round(d))
                    nrent = sum(1 for tok, f in self.dec.joker_tokens(ob["jokers_id"][i], ob["jokers"][i]) if f["rental"])
                    row["rent_paid"] = int(nrent * rent_rate)
                    G = oa["global"][i]
                    amt, cap = float(G[G_INTEREST_AMOUNT]), float(G[G_INTEREST_CAP]) * 25.0
                    row["interest_earned"] = int(round(amt * min(math.floor(d / 5.0), cap / 5.0))) if d >= 5 else 0
                    row["payout_pred"] = int(round(_l2inv(float(G[G_ROUND_EVAL_DOLLARS]))))
                    row["tags_held"] = "|".join(
                        self.dec.tags[k] for k in range(24) for _ in range(int(round(float(G[G_TAGS + k])))))
                    L.pending = row
                    row["roundeval_other_dollars"] = 0
                    row["_chips"] = float(ia["chips"])
                L.cur = None
            elif done:
                row["outcome"] = "lost"
                self._finish_play_stats(row)
                L.cur = None
        elif sb == "RoundEval":
            if t != A_CASH_OUT and L.pending is not None:
                # sells / consumable use between the clearing play and the cash out
                L.pending["roundeval_other_dollars"] = (L.pending["roundeval_other_dollars"] or 0)                     + int(round(ia["dollars"] - ib["dollars"]))
            if t == A_CASH_OUT:
                row = L.pending
                if row is not None:
                    row["dollars_after_cashout"] = int(round(ia["dollars"]))
                    row["payout_total"] = row["dollars_after_cashout"] - int(round(ib["dollars"]))
                    row["shop_entry_bonus"] = row["payout_total"] - row["payout_pred"]
                    if row["shop_entry_bonus"] != 0:
                        self.check["shop_entry_bonus_rows"] += 1
                        if not row["tags_held"]:
                            self.check["shop_entry_bonus_without_tag"] += 1
                    self.check["payout_pred_n"] += 1
                    if int(round(row["_chips"])) != row["total_score"]:
                        self.check["chips_vs_sum_mismatch"] += 1
                    self.check["chips_vs_sum_n"] += 1
                    L.pending = None
                S = dict.fromkeys(SHOP_COLS, "")
                S.update(seed=L.seed, stake=self.stake, ante=(row or {}).get("ante", ib["ante"]),
                         after_kind=(row or {}).get("kind", ""), dollars_in=int(round(ia["dollars"])),
                         n_actions=0, rerolls=0, jokers_bought=[], jokers_sold=[], packs_opened=[],
                         vouchers_bought=[], consumables_bought=[], consumables_used=[],
                         spend_jokers=0, spend_packs=0, spend_vouchers=0, spend_rerolls=0,
                         spend_consumables=0, spend_cards=0, sell_income=0, dollars_other=0,
                         jokers_gained_other=[], jokers_lost_other=[], jokers_sold_outside=L.outside_sold,
                         joker_offers=0,
                         offered_eternal=0, offered_perishable=0, offered_rental=0, cost_mismatch=0)
                L.shop = S
                L.outside_sold = []
                self._count_offers(S, oa, i)
        elif L.shop is not None and sb in ("Shop", "PackOpen"):
            self._shop_action(L, act, ib, ia, ob, oa, i)
        elif sb == "PackOpen":
            L.pre_actions += 1
            L.pre_dollars += int(round(ia["dollars"] - ib["dollars"]))

    @staticmethod
    def _finish_play_stats(row):
        sc = row.pop("_scores")
        types, tscore = row.pop("_types"), row.pop("_tscore")
        tot = sum(sc)
        row["total_score"] = int(round(tot))
        row["best_play_score"] = int(round(max(sc))) if sc else 0
        req = row["requirement"]
        row["score_over_req"] = round(tot / req, 6) if req else ""
        if types:
            row["top_played_hand"] = max(types, key=lambda h: (types[h], tscore[h]))
        row["plays_by_type"] = ";".join(f"{h}={n}" for h, n in types.most_common())
        row["score_by_type"] = ";".join(f"{h}={int(round(tscore[h]))}" for h, _ in types.most_common())

    def _count_offers(self, S, oa, i):
        d = self.dec
        sh, sx, sid = oa["shop"][i], oa["shop_x"][i], oa["shop_id"][i]
        for r in range(6):
            if sh[r, S_PRESENT] > .5 and int(np.argmax(sh[r, S_KIND:S_KIND + 5])) == 0:
                S["joker_offers"] += 1
                S["offered_eternal"] += int(sx[r, 0] > .5)
                S["offered_perishable"] += int(sx[r, 1] > .5)
                S["offered_rental"] += int(sx[r, 2] > .5)

    def _shop_action(self, L, act, ib, ia, ob, oa, i):
        d, S, t = self.dec, L.shop, act["type"]
        dd = float(ia["dollars"]) - float(ib["dollars"])
        S["n_actions"] += 1
        sh, sx, sid = ob["shop"][i], ob["shop_x"][i], ob["shop_id"][i]
        if t in (A_BUY, A_BUY_USE):
            r = int(act["index"])
            kind = int(np.argmax(sh[r, S_KIND:S_KIND + 5]))
            tok = d.offer_token(sid, sh, sx, r)
            cost = int(round(_l2inv(float(sh[r, S_COST]))))
            # the price is the row cost read from the observation; whatever else the dollars did in the same
            # action (buy-and-use of Hermit / Temperance pays out) goes to dollars_other
            spend = cost
            extra = int(round(dd)) + cost
            if extra:
                S["dollars_other"] += extra
                if t == A_BUY:
                    S["cost_mismatch"] += 1
                    if DEBUG_COST:
                        print("COSTMM", L.seed, S["ante"], kind, tok, "decoded", cost, "paid", -dd, file=sys.stderr)
            if kind == 0:
                S["spend_jokers"] += spend
                S["jokers_bought"].append(tok)
            elif kind == 1:
                S["spend_consumables"] += spend
                S["consumables_bought"].append(tok.split(":")[0])
                if t == A_BUY_USE:
                    S["consumables_used"].append(tok.split(":")[0])
            elif kind == 2:
                S["spend_cards"] += spend
            elif kind == 3:
                S["spend_vouchers"] += spend
                S["vouchers_bought"].append(tok.split(":")[0])
            else:
                S["spend_packs"] += spend
                S["packs_opened"].append(tok.split(":")[0])
        elif t == A_REROLL:
            S["rerolls"] += 1
            S["spend_rerolls"] += int(round(-dd))
            self._count_offers(S, oa, i)
        elif t == A_OPEN_PACK:
            r = SHOP_PACK_ROW0 + int(act["index"])
            S["spend_packs"] += int(round(-dd))
            S["packs_opened"].append(d.cat[int(sid[r])])
        elif t == A_SELL_J:
            toks = d.joker_tokens(ob["jokers_id"][i], ob["jokers"][i])
            # joker_tokens skips empty slots; slot index == position among present jokers
            idx = int(act["index"])
            S["jokers_sold"].append(toks[idx][0] if idx < len(toks) else "?")
            S["sell_income"] += int(round(dd))
        elif t == A_SELL_C:
            S["sell_income"] += int(round(dd))
        elif t in (A_USE_C, A_PICK):
            S["dollars_other"] += int(round(dd))
            if t == A_USE_C:
                S["consumables_used"].append(d.cat[int(ob["consumables_id"][i][int(act["index"])])])
            before = collections.Counter(tok for tok, _ in d.joker_tokens(ob["jokers_id"][i], ob["jokers"][i]))
            after = collections.Counter(tok for tok, _ in d.joker_tokens(oa["jokers_id"][i], oa["jokers"][i]))
            S["jokers_gained_other"] += list((after - before).elements())
            S["jokers_lost_other"] += list((before - after).elements())
        elif t == A_END_SHOP:
            toks = d.joker_tokens(ob["jokers_id"][i], ob["jokers"][i])
            S["dollars_out"] = int(round(ib["dollars"]))
            S["jokers_out"] = len(toks)
            S["joker_slots"] = int(round(float(ob["global"][i][G_JOKER_SLOTS]) * 10))
            S["free_slot_at_exit"] = int(len(toks) < S["joker_slots"])
            L.shops.append(S)
            L.shop = None
        elif t == A_MOVE_J or t == A_SKIP_PACK:
            pass
        else:
            S["dollars_other"] += int(round(dd))


def _join(v):
    return "|".join(v) if isinstance(v, list) else v


def require_revision4_net(policy, tool):
    """autopsy (and shop_oracle) are revision-4 tools: the env config is hard-coded to obs_version 4 and
    the decoders read the revision-4 board (10 joker rows, 16 hand cards, 4 consumables). With an obs_r5
    net they would silently play another game than evalkit does (no reach, no card order, no tier-2
    content), so they refuse."""
    if getattr(policy, "obs_r5", False):
        raise SystemExit(f"{tool} is a revision-4 tool (obs_version 4): this checkpoint is an env-revision-5 net "
                         "(obs_r5). Use evalkit.py / kit_panel.py / tactics_eval.py, which run revision 5.")


# ---------------------------------------------------------------------------
# The run loop (evalkit.run_panel + shadow env)
# ---------------------------------------------------------------------------
def run_autopsy(policy, seeds, *, device, stake, threads=6, chunk=256, step_cap=4000,
                guard_moves=2, record=None, log=print):
    """Returns (runs, blinds, shops, stats). record: dict seed -> {actions, trace} when given."""
    import torch
    import balatro_env as be
    import evalkit as ek
    import packed as P
    from policy import (C_PRESENT, IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT,
                        SUBSETS, K_BUCKETS, actions_to_dicts, needy_count_np, pick_ext, pick_k,
                        token_counts_np)

    require_revision4_net(policy, "autopsy")
    cfg = {"unlock_mode": "random", "stake": stake, "obs_version": 4, "auto_order": True}
    ap = Autopsy(stake)
    runs, blinds, shops = [], [], []
    stats = collections.Counter()
    t0 = time.time()
    for c0 in range(0, len(seeds), chunk):
        cs = list(seeds[c0:c0 + chunk])
        n = len(cs)
        vec = be.BalatroVecEnv(n, cfg, threads=threads)
        host, arrays = P.alloc_buffers(n)
        vec.bind_buffers(arrays)
        vec.reset_arrays(cs)
        sv = be.BalatroVecEnv(n, cfg, threads=threads)
        sobs, _, sinfo = sv.reset(cs)
        dev = {k: torch.empty_like(host[k], device=device) for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
        active = np.ones(n, dtype=bool)
        blinds_n = np.zeros(n, dtype=np.int64)
        steps = np.zeros(n, dtype=np.int64)
        consec = np.zeros(n, dtype=np.int64)
        last_blind = np.zeros(n, dtype=np.int64)
        lanes = [Lane(s) for s in cs]
        if record is not None:
            for L in lanes:
                L.actions, L.ver_trace = [], []
        obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])
        while active.any():
            if guard_moves >= 0:
                arrays["mask_b"][consec >= guard_moves, ek._TYPE_OFF + ek.A_MOVE_J] = 0
            cur_blind = arrays["obs_i"][:, ek._GID_OFF + 1]
            last_blind = np.where(cur_blind > 0, cur_blind, last_blind)
            k = pick_k(int(token_counts_np(obs_host).max()), getattr(policy, "k_buckets", K_BUCKETS))
            for key in dev:
                dev[key].copy_(host[key], non_blocking=True)
            obs = P.obs_dict(dev["obs_f"], dev["obs_i"])
            masks = P.mask_dict(dev["mask_b"], dev["mask_i"])
            with torch.autocast(device.type, dtype=torch.bfloat16), \
                    policy.with_ext(pick_ext(needy_count_np(obs_host), n)):
                ipack, _ = policy.act_packed(obs, masks, True, k_tokens=k)
            ip = ipack.cpu().numpy()
            a_type = np.ascontiguousarray(ip[:, IP_TYPE])
            a_sub = np.ascontiguousarray(ip[:, IP_SUB])
            a_ptr = np.ascontiguousarray(ip[:, IP_PTR])
            a_tgt = np.ascontiguousarray(ip[:, IP_TGT:IP_TGT + MAX_TGT])
            a_ntgt = np.ascontiguousarray(ip[:, IP_NTGT])
            # shadow actions (before the packed env overwrites its observation views)
            dicts = actions_to_dicts(a_type, a_sub, a_ptr, a_tgt, a_ntgt,
                                     obs_host["consumables_id"], obs_host["pack_id"])
            for j, dct in enumerate(dicts):
                if dct is None:
                    legal = sv.legal_actions(j)
                    dicts[j] = legal[0]
                    stats["fallback_rows"] += int(active[j])
            steps += active
            consec = np.where(a_type == ek.A_MOVE_J, consec + 1, 0)
            # packed step (identical to evalkit)
            vec.step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt)
            blinds_n += active & (arrays["blind_cleared"] > 0)
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            capped = active & ~done & (steps >= step_cap)
            # shadow step
            nobs, _r, _te, _tr, _m, ninfo = sv.step(dicts)
            # lockstep: the shadow must see what the policy saw
            diff = np.zeros(n, dtype=bool)
            for name in ("jokers_id", "jokers", "global", "shop_id", "shop", "consumables_id",
                         "hand", "shop_x", "global_ids"):
                dn = (nobs[name].reshape(n, -1) != obs_host[name].reshape(n, -1)).any(1)
                if (dn & active).any():
                    stats[f"lockstep_diff_{name}"] += int((dn & active).sum())
                diff |= dn
            sdone = np.array([("final_ante" in x) for x in ninfo])
            diff |= (sdone != done)
            # decode self-checks: dollars from the packed global vector vs shadow info
            gd = arrays["obs_f"][:, ek._OF["global"]["offset"] + G_DOLLARS]
            dd = np.array([_l2inv(float(v)) for v in gd])
            dv = np.array([x["dollars"] for x in ninfo])
            bad_d = np.abs(dd - dv) > 0.5
            stats["dollar_decode_mismatch"] += int((bad_d & active).sum())
            stats["lockstep_lanes_bad_steps"] += int((diff & active).sum())
            for j in np.nonzero(active)[0]:
                L = lanes[j]
                if diff[j]:
                    L.bad += 1
                fin = ninfo[j]
                won_j = bool(arrays["final_won"][j]) and not capped[j]
                ap.step(L, dicts[j], sinfo[j], fin, sobs, nobs, int(j), bool(done[j]), won_j,
                        bool(fin.get("blind_cleared")))
                if record is not None:
                    L.actions.append(dicts[j])
                    L.ver_trace.append(dict(
                        state_b=sinfo[j]["state"], dollars_b=sinfo[j]["dollars"], ante_b=sinfo[j]["ante"],
                        act=dicts[j],
                        last_play=(fin.get("last_play") or {}).get("score"), chips_a=fin["chips"],
                        done=bool(done[j]), state_a=fin["state"], dollars_a=fin["dollars"],
                        blind_chips_a=fin.get("blind_chips"),
                        jokers_b=[tk for tk, _ in ap.dec.joker_tokens(sobs["jokers_id"][j], sobs["jokers"][j])]))
            for j in np.nonzero(active & (done | capped))[0]:
                L = lanes[j]
                trunc = bool(arrays["truncated"][j]) or bool(capped[j])
                lb = int(last_blind[j])
                if L.cur is not None:       # truncated mid-blind
                    L.cur["outcome"] = "truncated"
                    ap._finish_play_stats(L.cur)
                runs.append(dict(
                    seed=cs[j], stake=stake,
                    won=int(bool(arrays["final_won"][j]) and not capped[j]),
                    final_ante=int(arrays["final_ante"][j]), blinds_cleared=int(blinds_n[j]),
                    last_blind=ek.BLIND_KEYS[lb - 1] if 0 < lb <= len(ek.BLIND_KEYS) else "",
                    steps=int(steps[j]), truncated=int(trunc), lockstep_ok=int(L.bad == 0),
                    blind_rows_cleared=L.cleared_rows))
                blinds += [{k: _join(v) for k, v in b.items() if not k.startswith("_")} for b in L.blinds]
                shops += [{k: _join(v) for k, v in s.items()} for s in L.shops]
                if record is not None:
                    record[cs[j]] = dict(actions=L.actions, trace=L.ver_trace)
                active[j] = False
            sobs, sinfo = nobs, ninfo
        log(f"  chunk {c0 // chunk + 1}/{(len(seeds) + chunk - 1) // chunk} done, {time.time() - t0:.0f}s")
        del vec, sv
    runs.sort(key=lambda r: r["seed"])
    stats.update({f"check_{k}": v for k, v in ap.check.items()})
    # skipped-blind requirement: derive from the (ante, kind) table of played blinds
    table = collections.defaultdict(set)
    for b in blinds:
        if b["outcome"] != "skipped" and b["requirement"] != "" and b["kind"] != "boss":
            table[(int(b["ante"]), b["kind"])].add(int(b["requirement"]))
    stats["req_table_ambiguous"] = sum(1 for v in table.values() if len(v) > 1)
    order = {r["seed"]: i for i, r in enumerate(runs)}
    blinds.sort(key=lambda b: (order[b["seed"]], int(b["row"])))
    shops.sort(key=lambda s: order[s["seed"]])
    for b in blinds:
        if b["outcome"] == "skipped":
            v = table.get((int(b["ante"]), b["kind"]), set())
            if len(v) == 1:
                b["requirement"] = next(iter(v))
                b["req_derived"] = 1
    stats["wall_s"] = time.time() - t0
    return runs, blinds, shops, stats


def write_csv(rows, cols, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Loading and formatting
# ---------------------------------------------------------------------------
def _pd():
    import pandas as pd
    return pd


def load_dir(d):
    pd = _pd()
    d = Path(d)
    R = pd.read_csv(d / "runs.csv")
    B = pd.read_csv(d / "blinds.csv", keep_default_na=False, na_values=[""])
    S = pd.read_csv(d / "shops.csv", keep_default_na=False, na_values=[""])
    for c in ("jokers", "skip_tag", "tags_held", "top_played_hand", "plays_by_type", "score_by_type"):
        if c in B:
            B[c] = B[c].fillna("")
    for c in ("jokers_bought", "jokers_sold", "packs_opened", "vouchers_bought", "consumables_bought",
              "consumables_used", "jokers_gained_other", "jokers_lost_other", "jokers_sold_outside"):
        if c in S:
            S[c] = S[c].fillna("")
    return R, B, S


def _f(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{100 * x:.{d}f}%" if pct else f"{x:.{d}f}"


def _table(headers, rows, title=None, note=None):
    cols = [[str(h)] + [str(r[i]) for r in rows] for i, h in enumerate(headers)]
    w = [max(len(c) for c in col) for col in cols]
    out = []
    if title:
        out.append(title)
    out.append("  ".join(h.rjust(w[i]) if i else h.ljust(w[i]) for i, h in enumerate(headers)))
    out.append("  ".join("-" * x for x in w))
    for r in rows:
        out.append("  ".join(str(v).rjust(w[i]) if i else str(v).ljust(w[i]) for i, v in enumerate(r)))
    if note:
        out.append(note)
    return "\n".join(out)


def _diff_ci(a, b):
    """mean(a) - mean(b) with a 95% normal interval (Welch); a, b numpy arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(a.mean() - b.mean()), 1.96 * se


def first_blind_per_ante(B):
    return B.sort_values(["seed", "row"]).groupby(["seed", "ante"], sort=False).head(1)


def _spend_cols(S):
    return [c for c in S.columns if c.startswith("spend_") and c != "spend_total"]


def _cum_spend(S):
    S = S.copy()
    S["spend_total"] = S[_spend_cols(S)].sum(axis=1)
    return S


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def t1(R, baseline=None, B=None, S=None):
    n = len(R)
    won = R["won"].to_numpy()
    p = won.mean()
    lines = [f"T1 sanity   n={n}  stake={int(R['stake'].iloc[0])}",
             f"  win {p:.4f} +/- {1.96 * math.sqrt(p * (1 - p) / n):.4f}   mean final_ante {R['final_ante'].mean():.3f}   "
             f"mean blinds_cleared {R['blinds_cleared'].mean():.2f}   truncated {int(R['truncated'].sum())}",
             f"  lockstep_ok {int(R['lockstep_ok'].sum())}/{n}   blind rows cleared == blinds_cleared: "
             f"{int((R['blind_rows_cleared'] == R['blinds_cleared']).sum())}/{n}"]
    h = R[R["won"] == 0]["final_ante"].value_counts().sort_index()
    lines.append("  death-ante histogram (losses): " + "  ".join(f"a{a}:{c}" for a, c in h.items())
                 + f"   (wins: {int(won.sum())})")
    if B is not None:
        drops = 0
        for _, g in B.sort_values(["seed", "row"]).groupby("seed"):
            a, k = g["ante"].to_numpy(), g["kind"].to_numpy()
            drops += int(any(a[i + 1] < a[i] or (k[i] == "boss" and k[i + 1] == "small" and a[i + 1] <= a[i])
                             for i in range(len(a) - 1)))
        v = collections.Counter(t for x in S["vouchers_bought"] for t in str(x).split("|") if t)
        runs_v = {k: S[S["vouchers_bought"].str.contains(k)]["seed"].nunique() for k in ("v_hieroglyph", "v_petroglyph")}
        lines.append(f"  ante counter went back (a Small blind follows a Boss of the same or a higher ante: Hieroglyph / Petroglyph): {drops}/{n} runs "
                     f"(runs buying v_hieroglyph {runs_v['v_hieroglyph']}, v_petroglyph {runs_v['v_petroglyph']}); "
                     "the by-ante tables use the game's ante counter, so a run can pass through an ante twice "
                     "(T2/T5/T6 take its FIRST visit; T3/T4/T7/T8/T9 count every visit)")
        lines.append("  vouchers bought (top 10): " + (", ".join(f"{k} {c}" for k, c in v.most_common(10)) or "none"))
    if baseline:
        pd = _pd()
        Bl = pd.read_csv(baseline)
        m = R.merge(Bl, on="seed", suffixes=("", "_b"))
        dw = m["won"] - m["won_b"]
        da = m["final_ante"] - m["final_ante_b"]
        k = len(m)
        se = lambda x: float(x.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")  # noqa: E731
        same = int(((m["won"] == m["won_b"]) & (m["final_ante"] == m["final_ante_b"]) & (m["blinds_cleared"] == m["blinds"])).sum())
        lines.append(f"  vs baseline {Path(baseline).name} (n={k}; baseline build has the 8-slot hand window): "
                     f"win {m['won_b'].mean():.4f} -> {m['won'].mean():.4f}  d_win {dw.mean():+.4f} +/- {1.96 * se(dw):.4f}  "
                     f"d_ante {da.mean():+.3f} +/- {1.96 * se(da):.3f}  flips +{int((dw > 0).sum())}/-{int((dw < 0).sum())}  "
                     f"identical (won, final_ante, blinds) {same}/{k}")
    return "\n".join(lines)


def ante_frame(R, B, S):
    """Per-ante metrics used by T2 and --compare."""
    pd = _pd()
    F = first_blind_per_ante(B)
    rows = {}
    for a, g in F.groupby("ante"):
        nj = g["n_jokers"].sum()
        rows[a] = dict(
            alive=len(g), dollars_mean=g["dollars_at_start"].mean(), dollars_med=g["dollars_at_start"].median(),
            jokers=g["n_jokers"].mean(), free_slots=(g["joker_slots"] - g["n_jokers"]).mean(),
            rental=g["n_rental"].sum() / nj if nj else float("nan"),
            perish=g["n_perishable"].sum() / nj if nj else float("nan"),
            eternal=g["n_eternal"].sum() / nj if nj else float("nan"),
            dead=g["n_dead"].sum() / nj if nj else float("nan"),
            top_lvl=g["top_hand_level"].mean(), cons=g["n_consumables"].mean())
    A = pd.DataFrame.from_dict(rows, orient="index")
    A.index.name = "ante"
    return A


def t2(R, B, S):
    A = ante_frame(R, B, S)
    rows = [[a, int(r.alive), _f(r.dollars_mean, 1), _f(r.dollars_med, 1), _f(r.jokers), _f(r.free_slots),
             _f(r.rental, 1, True), _f(r.perish, 1, True), _f(r.eternal, 1, True), _f(r.dead, 1, True),
             _f(r.top_lvl), _f(r.cons)] for a, r in A.iterrows()]
    return _table(["ante", "alive", "$mean", "$med", "jokers", "free_sl", "rental", "perish", "eternal",
                   "dead", "toplvl", "cons"], rows,
                  "T2 state at the start of the first blind played or skipped in each ante "
                  "(joker shares are of held jokers)")


def t3(R, B, S):
    X = B[B["outcome"].isin(["cleared", "lost", "truncated"])].copy()
    X["bo"] = X["best_play_score"] / X["requirement"]
    rows = []
    order = {"small": 0, "big": 1, "boss": 2}
    for (a, k), g in sorted(X.groupby(["ante", "kind"]), key=lambda kv: (kv[0][0], order[kv[0][1]])):
        c, lo = g[g["outcome"] == "cleared"], g[g["outcome"] == "lost"]
        rows.append([a, k, len(g), _f(len(c) / len(g), 1, True), _f(c["score_over_req"].median(), 2),
                     _f((c["plays"] >= c["hands"]).mean(), 1, True) if len(c) else "-",
                     _f((g["plays"] / g["hands"]).mean(), 2), _f(g["bo"].median(), 2), len(lo),
                     _f(lo["score_over_req"].median(), 2) if len(lo) else "-"])
    return _table(["ante", "kind", "n", "clear", "s/req cleared", "last hand", "plays/hands",
                   "best/req", "n lost", "s/req lost"], rows,
                  "T3 scoring by ante and blind kind (blinds played; s/req = median total_score / requirement; "
                  "last hand = share of cleared blinds with plays >= hands available; best/req = median "
                  "best_play_score / requirement over all played blinds)")


def t4(R, B, S):
    C = B[B["outcome"] == "cleared"]
    S = _cum_spend(S)
    rows = []
    for a in sorted(S["ante"].unique()):
        s = S[S["ante"] == a]
        c = C[C["ante"] == a]
        ci = c["interest_earned"].dropna()
        rows.append([a, len(s), _f(ci.mean()) if len(ci) else "-", _f(c["payout_total"].mean(), 1),
                     _f(s["spend_total"].mean(), 1), _f(s["spend_jokers"].mean(), 1),
                     _f(s["spend_packs"].mean(), 1), _f(s["spend_vouchers"].mean(), 1),
                     _f(s["spend_rerolls"].mean(), 1), _f(s["spend_consumables"].mean(), 1),
                     _f(s["rerolls"].mean()), _f((s["dollars_out"] >= 25).mean(), 1, True),
                     _f(s["sell_income"].mean(), 1), _f(s["dollars_out"].mean(), 1)])
    return _table(["ante", "shops", "interest/rnd", "payout/rnd", "spend", "jokers", "packs", "vouchers",
                   "rerolls$", "cons", "rerolls#", "out>=25", "sell$", "$out"], rows,
                  "T4 economy by ante (shop ante = ante of the blind just cleared; interest and payout are per "
                  "cleared round; spend columns are $ per shop visit)",
                  note="  interest_earned is DERIVED (amount x min(floor($/5), cap/5) on the exact dollars at "
                       "RoundEval); payout/rnd is the exact cash-out money and includes it.")


def t5(R, B, S):
    S = _cum_spend(S)
    F = first_blind_per_ante(B)
    rr = R.set_index("seed")
    lines = ["T5 early state: survivors (final_ante >= 7, incl. wins) minus casualties (die at ante <= 6), "
             "at the start of the ante; difference +/- 95% interval (Welch)"]
    rows = []
    for a in (2, 3, 4):
        g = F[F["ante"] == a].copy()
        g["final"] = rr.loc[g["seed"], "final_ante"].to_numpy()
        spend_before = S[S["ante"] < a].groupby("seed")[["spend_total", "rerolls"]].sum()
        g = g.join(spend_before, on="seed")
        g[["spend_total", "rerolls"]] = g[["spend_total", "rerolls"]].fillna(0)
        sv, ca = g[g["final"] >= 7], g[g["final"] <= 6]
        for name, col in (("dollars", "dollars_at_start"), ("jokers", "n_jokers"), ("top hand level", "top_hand_level"),
                          ("cum spend $", "spend_total"), ("cum rerolls", "rerolls")):
            d, ci = _diff_ci(sv[col], ca[col])
            rows.append([a, name, len(sv), len(ca), _f(sv[col].mean()), _f(ca[col].mean()), f"{d:+.2f} +/- {ci:.2f}"])
    lines.append(_table(["ante", "variable", "n surv", "n cas", "mean surv", "mean cas", "diff +/- 95%"], rows))
    return "\n".join(lines)


def base_key(tok):
    return tok.split(":")[0]


def t6(R, B, S, min_n=25, top=12):
    F = first_blind_per_ante(B)
    g = F[F["ante"] == 4]
    rr = R.set_index("seed")["final_ante"]
    reach = (rr.loc[g["seed"]].to_numpy() >= 7).astype(float)
    n = len(g)
    base = reach.mean() if n else float("nan")
    held = [set(base_key(t) for t in j.split("|") if t) for j in g["jokers"]]
    cnt, hit = collections.Counter(), collections.Counter()
    for h, r in zip(held, reach):
        for k in h:
            cnt[k] += 1
            hit[k] += r
    rows = []
    for k, c in cnt.items():
        if c >= min_n:
            p = hit[k] / c
            rows.append((k, c, p, p - base, math.sqrt(p * (1 - p) / c)))
    rows.sort(key=lambda r: r[3])

    def fmt(r):
        return [r[0], r[1], _f(r[1] / n, 1, True), _f(r[2], 3), _f(r[3], 3), _f(r[4], 3)]
    hdr = ["joker", "n held", "hold share", "P(>=a7 | held)", "diff vs overall", "se"]
    out = [f"T6 joker lift at the start of ante 4: n alive={n}, overall P(reach ante >= 7)={_f(base, 3)} "
           f"(jokers held by >= {min_n} runs: {len(rows)}; se = sqrt(p(1-p)/n_held); diff is vs ALL alive runs, "
           f"not vs the not-holding group)"]
    if rows:
        out.append(_table(hdr, [fmt(r) for r in rows[::-1][:top]], "  best %d by difference" % top))
        out.append(_table(hdr, [fmt(r) for r in rows[:top]], "  worst %d by difference" % top))
    mh = sorted(cnt.items(), key=lambda kv: -kv[1])[:15]
    out.append(_table(["joker", "n held", "hold share", "P(>=a7 | held)"],
                      [[k, c, _f(c / n, 1, True), _f(hit[k] / c, 3)] for k, c in mh],
                      "  15 most held at the start of ante 4"))
    return "\n".join(out)


def _parse_kv(s):
    out = {}
    for part in str(s).split(";"):
        if "=" in part:
            k, v = part.rsplit("=", 1)
            out[k] = float(v)
    return out


def t7(R, B, S):
    X = B[B["plays"].fillna(0) > 0]
    buckets = [("1-2", 1, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7-8", 7, 8)]
    cnt = {b[0]: collections.Counter() for b in buckets}
    sco = {b[0]: collections.Counter() for b in buckets}
    for a, pt, st in zip(X["ante"], X["plays_by_type"], X["score_by_type"]):
        for name, lo, hi in buckets:
            if lo <= a <= hi:
                for k, v in _parse_kv(pt).items():
                    cnt[name][k] += v
                for k, v in _parse_kv(st).items():
                    sco[name][k] += v
    names = [b[0] for b in buckets]
    rows = []
    for h in HAND_NAMES:
        if not any(cnt[b][h] for b in names):
            continue
        rows.append([h] + [(_f(cnt[b][h] / max(sum(cnt[b].values()), 1), 1, True) + " / "
                            + (f"{sco[b][h] / cnt[b][h]:.0f}" if cnt[b][h] else "-")) for b in names])
    rows.append(["all plays (n)"] + [str(int(sum(cnt[b].values()))) for b in names])
    rows.append(["mean score/play"] + [f"{sum(sco[b].values()) / max(sum(cnt[b].values()), 1):.0f}" for b in names])
    return _table(["hand"] + ["ante " + b for b in names], rows,
                  "T7 hand types: share of plays / mean score per play, by ante bucket")


def t8(R, B, S):
    X = B[B["kind"].isin(["small", "big"])]
    rows = []
    for a in sorted(X["ante"].unique()):
        r = [a]
        for k in ("small", "big"):
            g = X[(X["ante"] == a) & (X["kind"] == k)]
            r += [len(g), _f((g["outcome"] == "skipped").mean(), 1, True) if len(g) else "-"]
        rows.append(r)
    tags = B[B["outcome"] == "skipped"]["skip_tag"].value_counts().head(10)
    t = _table(["ante", "n small", "small skipped", "n big", "big skipped"], rows,
               "T8 skips: share of Small/Big blinds skipped (among blinds reached)")
    t += "\n  tags taken (top 10): " + (", ".join(f"{k} {v}" for k, v in tags.items()) or "none")
    return t


def t9(R, B, S):
    lines = ["T9 stickers"]
    offers = S["joker_offers"].sum()
    if offers:
        lines.append(f"  joker offers seen in shops (initial stock + after each reroll): {int(offers)}; stickered share: "
                     f"eternal {_f(S['offered_eternal'].sum() / offers, 2, True)}  perishable "
                     f"{_f(S['offered_perishable'].sum() / offers, 2, True)}  rental {_f(S['offered_rental'].sum() / offers, 2, True)}")
    for label, col in (("jokers bought in shops", "jokers_bought"), ("jokers gained from packs/consumables", "jokers_gained_other")):
        toks = [t for s in S[col] for t in str(s).split("|") if t]
        nt = len(toks)
        if nt:
            lines.append(f"  {label}: {nt}; stickered share: " + "  ".join(
                f"{st} {_f(sum(1 for t in toks if ':' + st in t) / nt, 2, True)}" for st in ("eternal", "perishable", "rental")))
    C = B[B["outcome"] == "cleared"]
    rows = [[a, len(g), _f(g["rent_paid"].mean()), _f((g["n_rental"] > 0).mean(), 1, True)]
            for a, g in C[C["rent_paid"].notna()].groupby("ante")]
    lines.append(_table(["ante", "cleared rounds", "mean rent/round (DERIVED)", "rounds with a rental"], rows))
    F = first_blind_per_ante(B)
    r2 = [[a, len(F[F["ante"] == a]), _f((F[F["ante"] == a]["n_dead"] > 0).mean(), 1, True)] for a in (4, 5, 6)]
    lines.append(_table(["ante", "alive", "share holding >= 1 dead perishable"], r2))
    return "\n".join(lines)


def _isnan(x):
    return isinstance(x, float) and math.isnan(x)


def consistency(R, B, S, stats=None):
    """Validation 3: internal consistency of the three CSVs."""
    out = []
    n = len(R)
    ok_a = int((R["blind_rows_cleared"] == R["blinds_cleared"]).sum())
    out.append(f"  [3a] cleared blind rows == blinds_cleared (evalkit counter): {ok_a}/{n} seeds")
    last = B.sort_values(["seed", "row"]).groupby("seed").tail(1).set_index("seed")
    rr = R.set_index("seed")
    lost_ok = sum(1 for s in rr.index if (last.loc[s, "outcome"] == "lost") == (rr.loc[s, "won"] == 0 and rr.loc[s, "truncated"] == 0))
    won_ok = sum(1 for s in rr.index if rr.loc[s, "won"] == 1 and last.loc[s, "outcome"] == "cleared" and last.loc[s, "kind"] == "boss")
    out.append(f"  [3b] last blind row is 'lost' iff the run was lost: {lost_ok}/{n} seeds; won runs whose last row is a "
               f"cleared boss: {won_ok}/{int(rr['won'].sum())}")
    shops_by = {s: g.reset_index(drop=True) for s, g in S.groupby("seed", sort=False)}
    cmp_n = mism = expl = 0
    shop_link = shop_link_bad = 0
    for s, g in B.sort_values(["seed", "row"]).groupby("seed", sort=False):
        sh = shops_by.get(s)
        j = 0
        prev = None
        for _, r in g.iterrows():
            if prev is not None:
                if prev["outcome"] == "cleared":
                    exp = sh.loc[j - 1, "dollars_out"] if sh is not None and 0 <= j - 1 < len(sh) else None
                else:
                    exp = prev["dollars_after_skip"]
                if exp is not None and not _isnan(exp):
                    cmp_n += 1
                    if int(exp) + int(r["pre_action_dollars"]) != int(r["dollars_at_start"]):
                        mism += 1
                    elif r["n_pre_actions"] > 0:
                        expl += 1
            if r["outcome"] == "cleared" and not _isnan(r["dollars_after_cashout"]):
                if sh is not None and j < len(sh):
                    shop_link += 1
                    if int(sh.loc[j, "dollars_in"]) != int(r["dollars_after_cashout"]):
                        shop_link_bad += 1
                j += 1
            prev = r
    out.append(f"  [3c] dollars_out of the previous shop (or dollars_after_skip) + pre_action_dollars == dollars_at_start of the next blind: "
               f"{cmp_n} links, {mism} unexplained mismatches; {expl} links differ by exactly the dollars of "
               f"actions taken in BlindSelect / skip-tag PackOpen before the blind decision (pre_action_dollars: sells, "
               f"consumable use, tag packs)")
    out.append(f"  [3d] shop dollars_in == dollars_after_cashout of the cleared blind before it: {shop_link - shop_link_bad}/{shop_link}")
    sp = S[_spend_cols(S)].sum(axis=1)
    resid = (S["dollars_in"] - S["dollars_out"]) - (sp - S["sell_income"] - S["dollars_other"])
    nbuy = sum(1 for s in S["jokers_bought"] if s)
    out.append(f"  [3e] dollars_in - dollars_out == spend - sell_income - dollars_other (dollars_other = money from "
               f"consumables / pack picks): {int((resid == 0).sum())}/{len(S)} shops exact; plain buys: price == shop-row cost (mismatches): "
               f"{int(S['cost_mismatch'].sum())} mismatches")
    C = B[(B["outcome"] == "cleared") & B["payout_total"].notna()]
    out.append(f"  [3f] cash-out money == engine round_eval_dollars read before the cash out (payout_pred): "
               f"{int((C['payout_total'] == C['payout_pred']).sum())}/{len(C)} cleared rounds")
    if stats:
        out.append("  [3g] in-run counters: " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items()) if not k.startswith("wall")))
    return "\n".join(out)


NOT_MEASURED = """NOT MEASURED / DERIVED (listed so no column is read as more than it is)
  - Joker offers inside booster packs (Buffoon pack choices): not counted; "offers seen" in T9 are shop-slot
    offers only (initial stock and after each reroll). Jokers taken from packs show as jokers_gained_other.
  - Plays, discards and scores are measured for blinds actually played; skipped blinds have none.
  - requirement of a SKIPPED blind is DERIVED from the (ante, kind) requirement of played small/big blinds of the
    same stake (req_derived=1); blank when no played blind of that (ante, kind) exists.
  - interest_earned is DERIVED: interest_amount x min(floor(dollars/5), cap/5) from the exact dollars at
    RoundEval (engine game.rs evaluate_round); cross-checked in aggregate by payout_pred (engine
    round_eval_dollars) == cash-out money, which includes it.
  - rent_paid is DERIVED: RENTAL_RATE (3) x rental jokers held at the clearing play (engine end_round); rent is taken
    inside the clearing play's dollar change and cannot be isolated from it. Rounds that end in a loss pay no rent.
  - Consumable use / joker sells during a blind are not logged per blind; sells before a shop are in
    shops.jokers_sold_outside; dollar changes in RoundEval before the cash out are in blinds.roundeval_other_dollars.
  - top_hand = highest-level hand type (ties broken by times played, then HAND_TYPES order).
  - Shop ante = ante of the blind just cleared (a boss clear bumps the game's own ante counter before the shop).
  - A run that wins has no cash-out after the final boss: its dollars_at_roundeval / payout columns are blank."""


def build_report(d, baseline=None, validation_text=None):
    d = Path(d)
    R, B, S = load_dir(d)
    stats = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else None
    parts = [f"RUN AUTOPSY  {d.name}", "", NOT_MEASURED, "", "VALIDATION"]
    if validation_text:
        parts.append(validation_text.rstrip())
    parts.append("  --- this run (validation 3, internal consistency over the full run) ---")
    parts.append(consistency(R, B, S, stats))
    parts.append("")
    for fn in (lambda: t1(R, baseline, B, S), lambda: t2(R, B, S), lambda: t3(R, B, S), lambda: t4(R, B, S),
               lambda: t5(R, B, S), lambda: t6(R, B, S), lambda: t7(R, B, S), lambda: t8(R, B, S), lambda: t9(R, B, S)):
        parts.append(fn())
        parts.append("")
    text = "\n".join(parts)
    (d / "report.txt").write_text(text, encoding="utf-8")
    return text


def compare(dirs):
    data = []
    for d in dirs:
        R, B, S = load_dir(d)
        data.append((f"s{int(R['stake'].iloc[0])}", R, B, S))
    labels = [x[0] for x in data]
    out = ["COMPARE by ante: " + " | ".join(f"{lb}={d}" for lb, d in zip(labels, dirs)), ""]

    def lost_small_big(B):
        last = B.sort_values(["seed", "row"]).groupby("seed").tail(1)
        last = last[last["outcome"] == "lost"]
        return last["kind"].isin(["small", "big"]).mean()

    out.append(_table(["metric"] + labels, [
        ["n runs"] + [len(R) for _, R, _, _ in data],
        ["win"] + [_f(R["won"].mean(), 3) for _, R, _, _ in data],
        ["mean final_ante"] + [_f(R["final_ante"].mean(), 2) for _, R, _, _ in data],
        ["share of losses on small/big"] + [_f(lost_small_big(B), 1, True) for _, _, B, _ in data]], "overall"))
    out.append("")
    A = [ante_frame(R, B, S) for _, R, B, S in data]
    antes = sorted(set().union(*[set(a.index) for a in A]))

    def block(title, getters, fmtd):
        rows = []
        for a in antes:
            row = [a]
            for fa in getters:
                try:
                    row.append(fmtd(fa(a)))
                except Exception:
                    row.append("-")
            rows.append(row)
        out.append(_table(["ante"] + labels, rows, title))
        out.append("")

    def col(i, name):
        return lambda a: A[i].loc[a, name]

    for title, name, fm in (("runs alive at the start of the ante", "alive", lambda x: str(int(x))),
                            ("mean dollars at start", "dollars_mean", lambda x: _f(x, 1)),
                            ("median dollars at start", "dollars_med", lambda x: _f(x, 1)),
                            ("mean jokers held", "jokers", lambda x: _f(x, 2)),
                            ("mean free joker slots", "free_slots", lambda x: _f(x, 2)),
                            ("share of held jokers rental", "rental", lambda x: _f(x, 1, True)),
                            ("share of held jokers perishable", "perish", lambda x: _f(x, 1, True)),
                            ("share of held jokers eternal", "eternal", lambda x: _f(x, 1, True)),
                            ("share of held jokers dead", "dead", lambda x: _f(x, 1, True)),
                            ("mean top hand level", "top_lvl", lambda x: _f(x, 2)),
                            ("mean consumables", "cons", lambda x: _f(x, 2))):
        block(title, [col(i, name) for i in range(len(data))], fm)

    def played(i):
        b = data[i][2]
        return b[b["outcome"].isin(["cleared", "lost", "truncated"])]

    for kind in ("small", "big", "boss"):
        for title, fn, fm in (
                (f"{kind}: clear rate", lambda g: (g["outcome"] == "cleared").mean(), lambda x: _f(x, 1, True)),
                (f"{kind}: median score/req on cleared", lambda g: g[g["outcome"] == "cleared"]["score_over_req"].median(), lambda x: _f(x, 2)),
                (f"{kind}: median score/req on lost", lambda g: g[g["outcome"] == "lost"]["score_over_req"].median(), lambda x: _f(x, 2))):
            getters = []
            for i in range(len(data)):
                P = played(i)
                getters.append(lambda a, P=P, fn=fn, kind=kind: fn(P[(P["ante"] == a) & (P["kind"] == kind)]))
            block(title, getters, fm)

    def shopcol(i, f):
        S = _cum_spend(data[i][3])
        return lambda a: f(S[S["ante"] == a])

    for title, f, fm in (("shops: mean spend $/visit", lambda s: s["spend_total"].mean(), lambda x: _f(x, 1)),
                         ("shops: mean rerolls/visit", lambda s: s["rerolls"].mean(), lambda x: _f(x, 2)),
                         ("shops: mean $ at exit", lambda s: s["dollars_out"].mean(), lambda x: _f(x, 1)),
                         ("shops: share leaving with >= $25", lambda s: (s["dollars_out"] >= 25).mean(), lambda x: _f(x, 1, True)),
                         ("shops: mean sell income", lambda s: s["sell_income"].mean(), lambda x: _f(x, 1))):
        block(title, [shopcol(i, f) for i in range(len(data))], fm)
    for title, c in (("mean interest earned per cleared round (DERIVED)", "interest_earned"),
                     ("mean cash-out payout per cleared round", "payout_total")):
        getters = []
        for i in range(len(data)):
            Bi = data[i][2]
            getters.append(lambda a, Bi=Bi, c=c: Bi[(Bi["outcome"] == "cleared") & (Bi["ante"] == a)][c].mean())
        block(title, getters, lambda x: _f(x, 2))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Validation 1 (evalkit agreement) and 2 (independent single-env replay)
# ---------------------------------------------------------------------------
ENV_EXTRA = {"obs_version": 4, "auto_order": True}


def replay_single(dec, stake, seed, rec, cmp, mism):
    """Replay the recorded actions of one seed in a plain BalatroEnv and compare, step by step, with what the
    shadow vector env reported; also derive blind rows with an independent walker. Returns the walker rows."""
    import balatro_env as be
    env = be.BalatroEnv({"unlock_mode": "random", "stake": stake, **ENV_EXTRA})
    obs, _mask, info = env.reset(seed=seed)
    cur, rows = None, []
    for a, tr in zip(rec["actions"], rec["trace"]):
        toks = [t for t, _ in dec.joker_tokens(obs["jokers_id"], obs["jokers"])]
        for name, ok in (("jokers_before", toks == tr["jokers_b"]), ("state_before", info["state"] == tr["state_b"]),
                         ("dollars_before", info["dollars"] == tr["dollars_b"]), ("ante_before", info["ante"] == tr["ante_b"])):
            cmp[name] += 1
            mism[name] += (not ok)
        obs2, _r, term, _tr, _m, info2 = env.step(a)
        cmp["terminated"] += 1
        mism["terminated"] += (bool(term) != tr["done"])
        if not tr["done"]:
            for name, ok in (("state_after", info2["state"] == tr["state_a"]), ("dollars_after", info2["dollars"] == tr["dollars_a"]),
                             ("chips_after", info2["chips"] == tr["chips_a"]),
                             ("blind_chips_after", info2["blind_chips"] == tr["blind_chips_a"])):
                cmp[name] += 1
                mism[name] += (not ok)
        if a["type"] == A_PLAY and tr["last_play"] is not None:
            cmp["play_score"] += 1
            mism["play_score"] += (float((info2.get("last_play") or {}).get("score", -1)) != float(tr["last_play"]))
        # independent walker
        if info["state"] == "BlindSelect" and a["type"] == A_SELECT:
            cur = dict(ante=info["ante"], dollars_at_start=int(round(info["dollars"])), jokers="|".join(toks),
                       blind_key=info2["blind"], requirement=int(round(info2["blind_chips"])))
        elif info["state"] == "SelectingHand" and cur is not None and a["type"] in (A_PLAY, A_DISCARD):
            if info2["state"] == "RoundEval" or term:
                cur["total_score"] = int(round(info2["chips"]))
                cur["outcome"] = "cleared" if (info2["state"] == "RoundEval" or info2["won"]) else "lost"
                rows.append(cur)
                cur = None
        obs, info = obs2, info2
        if term:
            break
    return rows


def validate(args, log=print):
    import torch
    import evalkit as ek
    from resguard import lower_priority
    lower_priority()
    device = torch.device("cuda")
    if args.vram_fraction:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    pol = ek.load_policy(args.ckpt, device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dec = Decoder()
    lines = [f"  checkpoint {Path(args.ckpt).name}; {args.val_n} SOLVE seeds per stake, chunk {args.chunk}, threads {args.threads}"]
    for stake in args.val_stakes:
        seeds = ek.panel_seeds("SOLVE", args.val_n)
        record = {}
        runs, blinds, shops, stats = run_autopsy(pol, seeds, device=device, stake=stake, threads=args.threads,
                                                 chunk=args.chunk, record=record, log=log)
        rows, _ = ek.run_panel(pol, seeds, device=device, stake=stake, threads=args.threads, chunk=args.chunk,
                               env_extra=dict(ENV_EXTRA))
        cmp1 = mism1 = 0
        for a, b in zip(runs, rows):
            assert a["seed"] == b["seed"]
            for k, k2 in (("won", "won"), ("final_ante", "final_ante"), ("blinds_cleared", "blinds"),
                          ("last_blind", "last_blind"), ("steps", "steps")):
                cmp1 += 1
                if a[k] != b[k2]:
                    mism1 += 1
                    log(f"MISMATCH {a['seed']} {k}: autopsy {a[k]} evalkit {b[k2]}")
        lines.append(f"  [1] stake {stake}: {len(seeds)} seeds, autopsy runs.csv vs evalkit.run_panel (same build, same "
                     f"seeds): {cmp1} field comparisons (won, final_ante, blinds, last_blind, steps), {mism1} mismatches")
        lines.append(f"      lockstep (shadow env obs == packed env obs on jokers, jokers features, global, hand, shop, "
                     f"consumables, global_ids, every step): {stats.get('lockstep_lanes_bad_steps', 0)} divergent lane-steps; "
                     f"decoded dollars (obs) vs info dollars mismatches {stats.get('dollar_decode_mismatch', 0)}; "
                     f"fallback (a_type<0) rows {stats.get('fallback_rows', 0)}")
        cmp, mism = collections.Counter(), collections.Counter()
        brow = collections.defaultdict(list)
        for b in blinds:
            if b["outcome"] != "skipped":
                brow[b["seed"]].append(b)
        rc = rm = 0
        for s in seeds:
            walk = replay_single(dec, stake, s, record[s], cmp, mism)
            mine = brow[s]
            if len(walk) != len(mine):
                mism["blind_row_count"] += 1
                log(f"row count differs {s}: walker {len(walk)} csv {len(mine)}")
            for w, m in zip(walk, mine):
                rc += 1
                for k in ("ante", "blind_key", "requirement", "dollars_at_start", "jokers", "total_score", "outcome"):
                    cmp["row." + k] += 1
                    if str(w[k]) != str(m[k]):
                        mism["row." + k] += 1
                        rm += 1
        steps_cmp = sum(v for k, v in cmp.items() if not k.startswith("row."))
        steps_mm = sum(v for k, v in mism.items() if not k.startswith("row."))
        lines.append(f"  [2] stake {stake}: independent replay of the recorded actions in a plain single BalatroEnv "
                     f"({len(seeds)} seeds): {steps_cmp} step-level comparisons (joker tokens, state, dollars, ante, chips, "
                     f"blind chips, per-play score, termination), {steps_mm} mismatches")
        lines.append(f"      blind rows re-derived by an independent walker over the single-env trace: {rc} rows x 7 fields "
                     f"(ante, blind key, requirement, dollars_at_start, joker tokens, total_score, outcome) = "
                     f"{sum(v for k, v in cmp.items() if k.startswith('row.'))} comparisons, "
                     f"{sum(v for k, v in mism.items() if k.startswith('row.'))} mismatches "
                     f"(blind_row_count mismatches {mism.get('blind_row_count', 0)})")
        if mism:
            lines.append("      mismatch detail: " + ", ".join(f"{k}={v}" for k, v in sorted(mism.items()) if v))
        sd = out / f"stake{stake}"
        sd.mkdir(exist_ok=True)
        write_csv(runs, RUN_COLS, sd / "runs.csv")
        write_csv(blinds, BLIND_COLS, sd / "blinds.csv")
        write_csv(shops, SHOP_COLS, sd / "shops.csv")
        R, B, S = load_dir(sd)
        lines.append(f"  [3] stake {stake} (same {len(seeds)} seeds):")
        lines.append(consistency(R, B, S, {k: v for k, v in stats.items()}))
    text = "\n".join(lines)
    (out / "validation.txt").write_text(text + "\n", encoding="utf-8")
    log(text)
    return text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def wait_for_resources(min_ram=3.0, min_commit=8.0, poll=60, max_wait=90 * 60, log=print):
    import resguard
    t0 = time.time()
    while True:
        ram, com = resguard.ram_free_gb(), resguard.commit_free_gb()
        if ram >= min_ram and com >= min_commit:
            return
        if time.time() - t0 > max_wait:
            raise SystemExit(f"resources still short after {max_wait}s (RAM {ram:.1f} GB, commit {com:.1f} GB)")
        log(f"[autopsy] waiting: RAM free {ram:.1f} GB (need {min_ram}), commit free {com:.1f} GB (need {min_commit})")
        time.sleep(poll)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--panel", default="SOLVE")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--vram-fraction", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--validation-file", default="", help="validation.txt to embed at the top of report.txt")
    ap.add_argument("--no-wait", action="store_true", help="skip the free RAM / commit wait before runs of > 64 seeds")
    ap.add_argument("--report", default="", metavar="DIR", help="rebuild DIR/report.txt from its CSVs")
    ap.add_argument("--compare", nargs="+", metavar="DIR", help="by-ante tables side by side")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--val-stakes", type=int, nargs="+", default=[8, 1])
    args = ap.parse_args()

    vt = Path(args.validation_file).read_text(encoding="utf-8") if args.validation_file else None
    if args.compare:
        print(compare(args.compare))
        return 0
    if args.report:
        print(build_report(args.report, args.baseline or None, vt))
        return 0
    if not args.ckpt or not args.out_dir:
        ap.error("--ckpt and --out-dir are required")
    if args.validate:
        validate(args)
        return 0

    import torch
    import evalkit as ek
    from resguard import lower_priority
    if args.n > 64 and not args.no_wait:
        wait_for_resources()
    lower_priority()
    device = torch.device("cuda")
    if args.vram_fraction:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    pol = ek.load_policy(args.ckpt, device)
    seeds = ek.panel_seeds(args.panel, args.n, args.first)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"autopsy {Path(args.ckpt).name} stake {args.stake} {args.panel}[{args.first}:{args.first + args.n}] -> {out}")
    runs, blinds, shops, stats = run_autopsy(pol, seeds, device=device, stake=args.stake, threads=args.threads,
                                             chunk=args.chunk)
    write_csv(runs, RUN_COLS, out / "runs.csv")
    write_csv(blinds, BLIND_COLS, out / "blinds.csv")
    write_csv(shops, SHOP_COLS, out / "shops.csv")
    (out / "stats.json").write_text(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in stats.items()},
                                               indent=1), encoding="utf-8")
    text = build_report(out, args.baseline or None, vt)
    print(text[:3000])
    print(f"wrote {out} ({stats['wall_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
