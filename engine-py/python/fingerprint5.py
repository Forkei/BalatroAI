"""Build fingerprint of an env-revision-5 net: what it plays, holds, buys and uses, game by game.

`autopsy.py` is a revision-4 tool (it refuses obs_r5 nets). This is its method ported to revision 5,
reusing its event extraction (`autopsy.Autopsy`: blind rows, shop rows) unchanged:

  * the policy plays exactly the evalkit greedy loop (packed vector env, obs_version 5, auto_order,
    guard-moves 2, bf16 autocast, unlock random, deck red; `endless` optional), so its outcomes
    must equal evalkit's rows for the same seeds;
  * a SHADOW dict-API vector env (same config, same seeds, the same actions translated with
    `policy.actions_to_dicts`) runs in lockstep and supplies what the packed buffers cannot: the
    hand type and exact score of every play (`info["last_play"]`), exact dollars, blind keys;
  * every step the shadow's observation is compared with the packed env's on every array the
    decoders read (and the revision-5 arrays `x5`, `x5_id`, `g_r5`, `tok_r5`); the joker count and
    the dollars decoded per lane are compared with the engine's own `lane_info`.

Revision-5 additions over autopsy: the rows past the old capacities (jokers 11-24, consumables
5-16, Voucher-Tag shop rows 10-15, all in `x5` / `x5_id`) are merged into the decoded board; the
two new action types (17 reroll_boss, 18 reach) are counted per run; every consumable used (in any
state, plus buy-and-use) and every pack pick is logged with its ante; blind rows carry the 12 hand
levels.

Left out of the port (say so when quoting): autopsy's validation 2 (independent replay of each
seed in a single BalatroEnv) and its tables T1-T9 / --compare (the comparison here is `--analyse`,
written for the v6a question). Validation here = (1) outcomes equal to evalkit / committed rows,
(2) lockstep + lane_info decode checks every step, (3) autopsy's own CSV consistency checks.

CLI
  fingerprint5.py --ckpt CK --stake S [--endless] --n N --out-dir DIR     collect
  fingerprint5.py --validate-rows DIR --rows committed.csv                 outcome check
  fingerprint5.py --analyse NAME=DIR[,DIR_ENDLESS] ... --tables-dir OUT    comparison tables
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

import autopsy as AU  # noqa: E402

A_USE_C, A_BUY_USE, A_PICK, A_MOVE_J = AU.A_USE_C, AU.A_BUY_USE, AU.A_PICK, AU.A_MOVE_J
A_REROLL_BOSS, A_REACH = 17, 18

# ---------------------------------------------------------------------------
# Joker classes. XMULT / RETRIGGER / COPIER / FLAT come from shop_strategies (derived from the
# game's card texts, asserted there). FLAT is split by its text: an adder of Mult ({C:mult}+ /
# {C:red}+ / "to Mult") is FLAT_MULT, the rest FLAT_CHIPS. SCALING = jokers whose own value grows
# over the run (text "gains" / "grows", plus Green Joker, Runner, Ceremonial Dagger, Madness,
# Fortune Teller, Throwback, Supernova whose texts say "+X per ..."); it overlaps XMULT / FLAT.
# ECON = jokers that earn money (text "Earn $" / interest / sell value / Credit Card's debt).
# ---------------------------------------------------------------------------
from shop_strategies import COPIER, FLAT, RETRIGGER, XMULT  # noqa: E402

FLAT_CHIPS = frozenset("""j_arrowhead j_banner j_blue_joker j_bull j_castle j_clever j_crafty j_devious j_hiker
 j_ice_cream j_misprint j_odd_todd j_runner j_scary_face j_sly j_square j_stone j_stuntman j_wee j_wily""".split())
FLAT_MULT = FLAT - FLAT_CHIPS
SCALING = frozenset("""j_caino j_campfire j_castle j_constellation j_flash j_glass j_hiker j_hit_the_road j_hologram
 j_lucky_cat j_obelisk j_red_card j_ride_the_bus j_square j_trousers j_vampire j_wee j_yorick j_green_joker
 j_runner j_ceremonial j_madness j_fortune_teller j_throwback j_supernova""".split())
ECON = frozenset("""j_business j_cloud_9 j_delayed_grat j_egg j_faceless j_gift j_golden j_mail j_matador
 j_reserved_parking j_rocket j_rough_gem j_satellite j_ticket j_to_the_moon j_todo_list j_trading
 j_credit_card""".split())
assert FLAT_CHIPS <= FLAT and not (ECON & (FLAT | XMULT | RETRIGGER | COPIER))
CLASS_ORDER = ("copier", "retrigger", "xmult", "scaling", "flat_mult", "flat_chips", "economy", "other")


def joker_class(key: str) -> str:
    """Exclusive class (priority copier > retrigger > xmult > scaling > flat +mult > flat +chips > economy)."""
    for name, s in (("copier", COPIER), ("retrigger", RETRIGGER), ("xmult", XMULT), ("scaling", SCALING),
                    ("flat_mult", FLAT_MULT), ("flat_chips", FLAT_CHIPS), ("economy", ECON)):
        if key in s:
            return name
    return "other"


# ---------------------------------------------------------------------------
# Revision-5 board merge
# ---------------------------------------------------------------------------
def _x5():
    import balatro_env as be
    return be.env_spec()["X5"]


def merge5(o: dict, X5: dict) -> dict:
    """The obs dict with the x5 rows appended: jokers 10 -> 24, consumables 4 -> 16, shop 9 -> 15
    (rows 9.. are the extra Voucher-Tag vouchers, Buy index N_SHOP + r). Other keys unchanged."""
    x, xi = np.asarray(o["x5"]), np.asarray(o["x5_id"])
    n = x.shape[0]
    fj, fc, fs = o["jokers"].shape[-1], o["consumables"].shape[-1], o["shop"].shape[-1]
    nj, nc, nv = X5["JOK_X5"], X5["CONS_X5"], X5["VOUCH_X5"]
    m = dict(o)
    m["jokers_id"] = np.concatenate([o["jokers_id"], xi[:, X5["ID_JOKERS"]:X5["ID_JOKERS"] + nj]], 1)
    m["jokers"] = np.concatenate([o["jokers"], x[:, X5["JOKERS"]:X5["JOKERS"] + nj * fj].reshape(n, nj, fj)], 1)
    m["consumables_id"] = np.concatenate([o["consumables_id"], xi[:, X5["ID_CONS"]:X5["ID_CONS"] + nc]], 1)
    m["consumables"] = np.concatenate([o["consumables"], x[:, X5["CONS"]:X5["CONS"] + nc * fc].reshape(n, nc, fc)], 1)
    m["shop_id"] = np.concatenate([o["shop_id"], xi[:, X5["ID_SHOP"]:X5["ID_SHOP"] + nv]], 1)
    m["shop"] = np.concatenate([o["shop"], x[:, X5["SHOP"]:X5["SHOP"] + nv * fs].reshape(n, nv, fs)], 1)
    m["shop_x"] = np.concatenate([o["shop_x"], np.zeros((n, nv, o["shop_x"].shape[-1]), o["shop_x"].dtype)], 1)
    return m


BLIND_COLS5 = AU.BLIND_COLS + ["levels"]
RUN_COLS5 = AU.RUN_COLS + ["endless", "boss_rerolls", "boss_reroll_antes", "reaches", "moves", "uses", "picks",
                           "jokers_end", "levels_end", "dollars_end", "lane_checks_bad"]


class Autopsy5(AU.Autopsy):
    """autopsy.Autopsy on the merged revision-5 board, plus hand levels on every blind row."""

    def _new_blind_row(self, L, ib, ob, i, kind_i, outcome):
        row = super()._new_blind_row(L, ib, ob, i, kind_i, outcome)
        lv, _ = AU.hand_levels(ob["global"][i])
        row["levels"] = ";".join(str(v) for v in lv)
        return row


class Extra:
    """Per-lane counters the autopsy rows do not hold."""
    __slots__ = ("boss_rerolls", "br_antes", "reaches", "moves", "uses", "picks", "last_jokers", "last_levels",
                 "last_dollars", "bad")

    def __init__(self):
        self.boss_rerolls = self.reaches = self.moves = self.bad = 0
        self.br_antes, self.uses, self.picks = [], [], []
        self.last_jokers = self.last_levels = ""
        self.last_dollars = 0


# ---------------------------------------------------------------------------
# The run loop: evalkit.run_panel + shadow env (autopsy.run_autopsy, revision 5)
# ---------------------------------------------------------------------------
def run_fingerprint(policy, seeds, *, device, stake, endless=False, threads=6, chunk=256, step_cap=4000,
                    guard_moves=2, log=print):
    import torch
    import balatro_env as be
    import evalkit as ek
    import packed as P
    from policy import (IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT, K_BUCKETS, actions_to_dicts,
                        needy_count_np, pick_ext, pick_k, token_counts_np)

    assert getattr(policy, "obs_r5", False), "fingerprint5 is for env-revision-5 nets (obs_r5)"
    X5 = _x5()
    cfg = {"unlock_mode": "random", "stake": stake, "obs_version": 5, "auto_order": True}
    if endless:
        cfg["endless"] = True
    ap = Autopsy5(stake)
    dec = ap.dec
    runs, blinds, shops = [], [], []
    stats = collections.Counter()
    type_hist = np.zeros(19, dtype=np.int64)
    t0 = time.time()
    cmp_names = ("jokers_id", "jokers", "global", "shop_id", "shop", "consumables_id", "hand", "shop_x",
                 "global_ids", "pack_id", "x5", "x5_id", "g_r5", "tok_r5")
    for c0 in range(0, len(seeds), chunk):
        cs = list(seeds[c0:c0 + chunk])
        n = len(cs)
        vec = be.BalatroVecEnv(n, cfg, threads=threads)
        host, arrays = P.alloc_buffers(n)
        vec.bind_buffers(arrays)
        vec.reset_arrays(cs)
        sv = be.BalatroVecEnv(n, cfg, threads=threads)
        sobs, _, sinfo = sv.reset(cs)
        msobs = merge5(sobs, X5)
        dev = {k: torch.empty_like(host[k], device=device) for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
        active = np.ones(n, dtype=bool)
        blinds_n = np.zeros(n, dtype=np.int64)
        steps = np.zeros(n, dtype=np.int64)
        consec = np.zeros(n, dtype=np.int64)
        last_blind = np.zeros(n, dtype=np.int64)
        lanes = [AU.Lane(s) for s in cs]
        extra = [Extra() for _ in cs]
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
            at = a_type[active]
            type_hist += np.bincount(at[at >= 0], minlength=19)[:19]
            cons_ids = np.concatenate([np.asarray(obs_host["consumables_id"]), np.asarray(obs_host["x5_id"])[
                :, X5["ID_CONS"]:X5["ID_CONS"] + X5["CONS_X5"]]], 1)
            dicts = actions_to_dicts(a_type, a_sub, a_ptr, a_tgt, a_ntgt, cons_ids, np.asarray(obs_host["pack_id"]))
            for j, dct in enumerate(dicts):
                if dct is None:
                    dicts[j] = sv.legal_actions(j)[0]
                    stats["fallback_rows"] += int(active[j])
            steps += active
            consec = np.where(a_type == ek.A_MOVE_J, consec + 1, 0)
            vec.step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt)
            blinds_n += active & (arrays["blind_cleared"] > 0)
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            capped = active & ~done & (steps >= step_cap)
            nobs, _r, _te, _tr, _m, ninfo = sv.step(dicts)
            diff = np.zeros(n, dtype=bool)
            for name in cmp_names:
                dn = (np.asarray(nobs[name]).reshape(n, -1) != np.asarray(obs_host[name]).reshape(n, -1)).any(1)
                if (dn & active & ~done).any():
                    stats[f"lockstep_diff_{name}"] += int((dn & active & ~done).sum())
                diff |= dn & ~done          # a finished lane's next obs is not compared (reset / terminal)
            sdone = np.array([("final_ante" in x) for x in ninfo])
            diff |= (sdone != done)
            stats["lockstep_lanes_bad_steps"] += int((diff & active).sum())
            mnobs = merge5(nobs, X5)
            for j in np.nonzero(active)[0]:
                L, E = lanes[j], extra[j]
                if diff[j]:
                    L.bad += 1
                fin = ninfo[j]
                act = dicts[j]
                t = int(act["type"])
                ante_b = sinfo[j]["ante"]
                # --- revision-5 extras (from the pre-step board) ---
                if t == A_REROLL_BOSS:
                    E.boss_rerolls += 1
                    E.br_antes.append(str(ante_b))
                elif t == A_REACH:
                    E.reaches += 1
                elif t == A_MOVE_J:
                    E.moves += 1
                elif t == A_USE_C:
                    E.uses.append(f"{ante_b}:{dec.cat[int(msobs['consumables_id'][j][int(act['index'])])]}")
                elif t == A_BUY_USE:
                    E.uses.append(f"{ante_b}:{dec.cat[int(msobs['shop_id'][j][int(act['index'])])]}")
                elif t == A_PICK:
                    E.picks.append(f"{ante_b}:{dec.cat[int(sobs['pack_id'][j][int(act['index'])])]}")
                toks = [tk for tk, _ in dec.joker_tokens(msobs["jokers_id"][j], msobs["jokers"][j])]
                E.last_jokers = "|".join(toks)
                E.last_levels = ";".join(str(v) for v in AU.hand_levels(sobs["global"][j])[0])
                E.last_dollars = int(round(sinfo[j]["dollars"]))
                won_j = bool(arrays["final_goal_reached"][j]) and not capped[j]
                cleared_at_done = won_j and not endless      # an endless game ends by a loss (or the cap)
                ap.step(L, act, sinfo[j], fin, msobs, mnobs, int(j), bool(done[j]), cleared_at_done,
                        bool(fin.get("blind_cleared")))
                # --- decode checks against the engine's own lane facts (not after the last step) ---
                if not done[j]:
                    li = vec.lane_info(int(j))
                    njt = int((mnobs["jokers"][j][:, AU.J_PRESENT] > .5).sum())
                    bad = (njt != li["n_jokers"]) + (abs(li["dollars"] - fin["dollars"]) > 1e-9) + (li["ante"] != fin["ante"])
                    stats["lane_checks"] += 1
                    if bad:
                        stats["lane_checks_bad"] += 1
                        E.bad += 1
            for j in np.nonzero(active & (done | capped))[0]:
                L, E = lanes[j], extra[j]
                trunc = bool(arrays["truncated"][j]) or bool(capped[j])
                lb = int(last_blind[j])
                if L.cur is not None:
                    L.cur["outcome"] = "truncated"
                    ap._finish_play_stats(L.cur)
                runs.append(dict(
                    seed=cs[j], stake=stake,
                    won=int(bool(arrays["final_goal_reached"][j]) and not capped[j]),
                    final_ante=int(arrays["final_ante"][j]), blinds_cleared=int(blinds_n[j]),
                    last_blind=ek.BLIND_KEYS[lb - 1] if 0 < lb <= len(ek.BLIND_KEYS) else "",
                    steps=int(steps[j]), truncated=int(trunc), lockstep_ok=int(L.bad == 0),
                    blind_rows_cleared=L.cleared_rows, endless=int(endless),
                    boss_rerolls=E.boss_rerolls, boss_reroll_antes="|".join(E.br_antes), reaches=E.reaches,
                    moves=E.moves, uses="|".join(E.uses), picks="|".join(E.picks), jokers_end=E.last_jokers,
                    levels_end=E.last_levels, dollars_end=E.last_dollars, lane_checks_bad=E.bad))
                blinds += [{k: AU._join(v) for k, v in b.items() if not k.startswith("_")} for b in L.blinds]
                shops += [{k: AU._join(v) for k, v in s.items()} for s in L.shops]
                active[j] = False
            sobs, sinfo, msobs = nobs, ninfo, mnobs
        log(f"  chunk {c0 // chunk + 1}/{(len(seeds) + chunk - 1) // chunk} done, {time.time() - t0:.0f}s")
        del vec, sv
    runs.sort(key=lambda r: r["seed"])
    stats.update({f"check_{k}": v for k, v in ap.check.items()})
    order = {r["seed"]: i for i, r in enumerate(runs)}
    blinds.sort(key=lambda b: (order[b["seed"]], int(b["row"])))
    shops.sort(key=lambda s: order[s["seed"]])
    names = ["select_blind", "skip_blind", "play", "discard", "sell_joker", "sell_consumable", "use_consumable",
             "move_joker", "buy", "buy_and_use", "reroll", "open_pack", "pick_pack_card", "skip_pack", "cash_out",
             "end_shop", "rearrange_hand", "reroll_boss", "reach"]
    stats["action_hist"] = {names[i]: int(type_hist[i]) for i in range(19) if type_hist[i]}
    stats["wall_s"] = time.time() - t0
    return runs, blinds, shops, stats


# ---------------------------------------------------------------------------
# Validation against committed evalkit rows
# ---------------------------------------------------------------------------
def validate_rows(d, rows_csv):
    import evalkit as ek
    R = {r["seed"]: r for r in csv.DictReader(open(Path(d) / "runs.csv", newline=""))}
    C = {r["seed"]: r for r in ek.read_rows(rows_csv)}
    keys = sorted(R)
    mism = collections.Counter()
    for s in keys:
        a, b = R[s], C[s]
        for k, k2 in (("won", "won"), ("final_ante", "final_ante"), ("blinds_cleared", "blinds"),
                      ("steps", "steps"), ("last_blind", "last_blind"), ("truncated", "truncated")):
            if str(a[k]) != str(b[k2]):
                mism[k] += 1
    return len(keys), dict(mism)


def main_collect(args):
    import torch
    import evalkit as ek
    from resguard import lower_priority
    lower_priority()
    torch.set_num_threads(args.torch_threads)
    device = torch.device("cpu")
    pol = ek.load_policy(args.ckpt, device)
    seeds = ek.panel_seeds("SOLVE", args.n, args.first)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"fingerprint5 {args.ckpt} stake {args.stake} endless {args.endless} SOLVE[{args.first}:{args.first + args.n}] -> {out}",
          flush=True)
    runs, blinds, shops, stats = run_fingerprint(pol, seeds, device=device, stake=args.stake, endless=args.endless,
                                                 threads=args.threads, chunk=args.chunk,
                                                 log=lambda m: print(m, flush=True))
    AU.write_csv(runs, RUN_COLS5, out / "runs.csv")
    AU.write_csv(blinds, BLIND_COLS5, out / "blinds.csv")
    AU.write_csv(shops, AU.SHOP_COLS, out / "shops.csv")
    (out / "stats.json").write_text(json.dumps({k: (round(v, 1) if isinstance(v, float) else v)
                                                for k, v in stats.items()}, indent=1), encoding="utf-8")
    lines = [f"collected {len(runs)} runs in {stats['wall_s']:.0f}s; lockstep bad lane-steps "
             f"{stats.get('lockstep_lanes_bad_steps', 0)}; lane_info decode mismatches {stats.get('lane_checks_bad', 0)} "
             f"of {stats.get('lane_checks', 0)}; fallback rows {stats.get('fallback_rows', 0)}"]
    if args.rows:
        nk, mm = validate_rows(out, args.rows)
        lines.append(f"[1] vs {Path(args.rows).name}: {nk} seeds x (won, final_ante, blinds, steps, last_blind, truncated): "
                     f"mismatches {mm or 'none'}")
    R, B, S = AU.load_dir(out)
    lines.append(AU.consistency(R, B, S, None))
    text = "\n".join(lines)
    (out / "validation.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


# ---------------------------------------------------------------------------
# Analysis (the v6a question)
# ---------------------------------------------------------------------------
def _keys(s):
    """Base keys of a '|'-joined token list ('j_x:foil|j_y' -> [j_x, j_y]; 'a:key' items -> key)."""
    out = []
    for t in str(s).split("|"):
        if not t or t == "nan":
            continue
        parts = t.split(":")
        out.append(parts[1] if parts[0].isdigit() else parts[0])
    return out


def _ante_items(s):
    """'3:c_mercury|4:c_venus' -> [(3, 'c_mercury'), (4, 'c_venus')]."""
    out = []
    for t in str(s).split("|"):
        if t and t != "nan" and ":" in t:
            a, k = t.split(":", 1)
            out.append((int(a), k))
    return out


HELD_CLASSES = (("xmult", XMULT), ("copier", COPIER), ("retrigger", RETRIGGER), ("scaling", SCALING),
                ("strong", XMULT | RETRIGGER | COPIER), ("flat_mult", FLAT_MULT), ("flat_chips", FLAT_CHIPS),
                ("economy", ECON))


def share_ci(x, n):
    """Ratio sum(x)/sum(n) over runs with a run-clustered 95% half-width (plays inside one run are not
    independent). x, n: per-run arrays."""
    x, n = np.asarray(x, float), np.asarray(n, float)
    m = n > 0
    x, n = x[m], n[m]
    k = len(n)
    if k < 2 or n.sum() == 0:
        return float("nan"), float("nan")
    p = x.sum() / n.sum()
    var = ((x - p * n) ** 2).sum() / (k - 1) / k / (n.mean() ** 2)
    return float(p), float(1.96 * math.sqrt(var))


def mean_ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan")
    return float(v.mean()), float(1.96 * v.std(ddof=1) / math.sqrt(len(v)))


def prop_ci(b):
    b = np.asarray(b, float)
    if not len(b):
        return float("nan"), float("nan")
    p = b.mean()
    return float(p), float(1.96 * math.sqrt(max(p * (1 - p), 1e-12) / len(b)))


def fmt_ci(p, h, pct=True, d=1):
    if p != p:
        return "-"
    return f"{100 * p:.{d}f} +/- {100 * h:.{d}f}" if pct else f"{p:.{d}f} +/- {h:.{d}f}"


def diff_str(a, b, pct=True, d=1):
    """(mean, half-width) pairs a, b -> 'b - a' with the combined (independent) half-width."""
    if a[0] != a[0] or b[0] != b[0]:
        return "-"
    dd, h = b[0] - a[0], math.sqrt(a[1] ** 2 + b[1] ** 2)
    sig = " *" if abs(dd) > h else ""
    return (f"{100 * dd:+.{d}f} +/- {100 * h:.{d}f}" if pct else f"{dd:+.{d}f} +/- {h:.{d}f}") + sig


class NetData:
    def __init__(self, name, d):
        import pandas as pd
        self.name = name
        self.R, self.B, self.S = AU.load_dir(d)
        for c in ("uses", "picks", "jokers_end", "boss_reroll_antes", "levels_end"):
            self.R[c] = self.R[c].fillna("").astype(str)
        self.B["levels"] = self.B["levels"].fillna("").astype(str)
        self.n = len(self.R)
        self.seeds = list(self.R["seed"])
        self.F = AU.first_blind_per_ante(self.B)
        last = self.B.sort_values(["seed", "row"]).groupby("seed").tail(1).set_index("seed")
        self.R["jokers_lastblind"] = self.R["seed"].map(last["jokers"]).fillna("").astype(str)
        self.R["lastblind_ante"] = self.R["seed"].map(last["ante"])
        self.R["lastblind_kind"] = self.R["seed"].map(last["kind"])
        peak = self.B.sort_values(["seed", "row"]).groupby("seed").tail(4).groupby("seed")["n_jokers"].max()
        self.R["peak_jokers_last4"] = self.R["seed"].map(peak).fillna(0).astype(int)
        self.pd = pd

    # per-run hand-type counts in an ante range -> (counts per run of hand h, plays per run)
    def hand_counts(self, lo, hi, seeds=None):
        X = self.B[(self.B["ante"] >= lo) & (self.B["ante"] <= hi) & (self.B["plays"].fillna(0) > 0)]
        if seeds is not None:
            X = X[X["seed"].isin(seeds)]
        per = collections.defaultdict(collections.Counter)
        score = collections.Counter()
        for s, pt, st in zip(X["seed"], X["plays_by_type"], X["score_by_type"]):
            for k, v in AU._parse_kv(pt).items():
                per[s][k] += v
            for k, v in AU._parse_kv(st).items():
                score[k] += v
        return per, score


def _hand_table(nets, buckets, seeds_of=None):
    rows = []
    for nd in nets:
        for name, lo, hi in buckets:
            per, score = nd.hand_counts(lo, hi, None if seeds_of is None else seeds_of(nd))
            runs = list(per)
            tot = np.array([sum(per[s].values()) for s in runs])
            allh = collections.Counter()
            for s in runs:
                allh.update(per[s])
            for h in AU.HAND_NAMES:
                if not allh[h]:
                    continue
                p, ci = share_ci([per[s][h] for s in runs], tot)
                rows.append(dict(net=nd.name, bucket=name, hand=h, plays=int(allh[h]), runs=len(runs),
                                 share=round(p, 4), ci95=round(ci, 4), mean_score=round(score[h] / allh[h], 1)))
    return rows


def _held(tokens_str, cls):
    return any(k in cls for k in _keys(tokens_str))


def analyse(specs, tables_dir, log=print):
    """specs: list of (name, gold_dir, white_endless_dir). Writes small CSVs to tables_dir and prints the
    comparison text (stdout)."""
    import pandas as pd
    td = Path(tables_dir)
    td.mkdir(parents=True, exist_ok=True)
    G = [NetData(nm, g) for nm, g, _ in specs]
    W = [NetData(nm, w) for nm, _, w in specs]
    out = []
    P = out.append
    names = [g.name for g in G]

    # ---- 0. outcomes -----------------------------------------------------------------------------
    rows = []
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            R = nd.R
            rows.append(dict(set=tag, net=nd.name, n=nd.n, win=round(R["won"].mean(), 4),
                             mean_final_ante=round(R["final_ante"].mean(), 3),
                             reach_a11=round((R["final_ante"] >= 11).mean(), 4),
                             reach_a12=round((R["final_ante"] >= 12).mean(), 4),
                             lockstep_ok=int(R["lockstep_ok"].sum()), lane_checks_bad=int(R["lane_checks_bad"].sum())))
    pd.DataFrame(rows).to_csv(td / "outcomes.csv", index=False)
    P("== outcomes (fingerprint runs) ==")
    P(pd.DataFrame(rows).to_string(index=False))

    # ---- 1. hand types ---------------------------------------------------------------------------
    gb = [("1-2", 1, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7-8", 7, 8)]
    wb = gb + [("9-10", 9, 10), ("11+", 11, 99)]
    hg = _hand_table(G, gb)
    hw = _hand_table(W, wb)
    hwin = _hand_table(G, gb, seeds_of=lambda nd: set(nd.R[nd.R["won"] == 1]["seed"]))
    for r in hg:
        r["set"] = "gold"
    for r in hw:
        r["set"] = "white_endless"
    for r in hwin:
        r["set"] = "gold_wins"
    H = pd.DataFrame(hg + hw + hwin)
    H.to_csv(td / "hand_types.csv", index=False)
    for st, bks in (("gold", gb), ("gold_wins", gb), ("white_endless", wb)):
        P(f"\n== hand types, share of plays (%, +/- 95% run-clustered), {st} ==")
        X = H[H["set"] == st]
        top = X.groupby("hand")["plays"].sum().sort_values(ascending=False).index[:7]
        hdr = "hand".ljust(16) + "".join(f"{nm + ' ' + b:>22}" for b, _, _ in bks for nm in names)
        P(hdr)
        for h in top:
            line = h.ljust(16)
            for b, _, _ in bks:
                for nm in names:
                    y = X[(X["net"] == nm) & (X["bucket"] == b) & (X["hand"] == h)]
                    line += f"{fmt_ci(float(y['share'].iloc[0]), float(y['ci95'].iloc[0])) if len(y) else '-':>22}"
            P(line)
        line = "plays (runs)".ljust(16)
        for b, _, _ in bks:
            for nm in names:
                y = X[(X["net"] == nm) & (X["bucket"] == b)]
                line += f"{str(int(y['plays'].sum())) + ' (' + str(int(y['runs'].max() if len(y) else 0)) + ')':>22}"
        P(line)

    # Pair as the top hand of a blind, from ante 3 (the old fingerprint's number)
    P("\n== share of blinds played from ante 3 whose most-played hand is Pair ==")
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            X = nd.B[(nd.B["ante"] >= 3) & (nd.B["plays"].fillna(0) > 0)]
            P(f"  {tag:14s} {nd.name}: {fmt_ci(*prop_ci((X['top_played_hand'] == 'Pair').to_numpy()))}  (n={len(X)})")

    # ---- 2. hand levels ---------------------------------------------------------------------------
    rows = []
    for tag, nets, antes in (("gold", G, (2, 3, 4, 5, 6, 7, 8)), ("white_endless", W, (4, 6, 8, 9, 10, 11, 12))):
        for nd in nets:
            for a in antes:
                g = nd.F[nd.F["ante"] == a]
                if not len(g):
                    continue
                L = np.array([[int(v) for v in s.split(";")] for s in g["levels"]])
                top = collections.Counter(AU.HAND_NAMES[int(np.argmax(r))] if r.max() > 1 else "none" for r in L)
                rows.append(dict(set=tag, net=nd.name, ante=a, alive=len(g),
                                 pair_level=round(L[:, AU.HAND_NAMES.index("Pair")].mean(), 2),
                                 max_level=round(L.max(1).mean(), 2), sum_levels=round(L.sum(1).mean(), 2),
                                 top_levelled=";".join(f"{k}={v}" for k, v in top.most_common(4))))
    LV = pd.DataFrame(rows)
    LV.to_csv(td / "hand_levels.csv", index=False)
    P("\n== hand levels at the start of the ante (mean; top_levelled = most-levelled hand type, ties -> first) ==")
    P(LV.to_string(index=False))

    # ---- 3. jokers held by class ---------------------------------------------------------------------
    rows = []
    for tag, nets, points in (("gold", G, (3, 4, 5, "last", "end", "end_wins")),
                              ("white_endless", W, (3, 4, 5, 9, 11, "last", "end"))):
        for nd in nets:
            for pt in points:
                if pt == "end":
                    toks = nd.R["jokers_end"]
                elif pt == "last":
                    toks = nd.R["jokers_lastblind"]
                elif pt == "end_wins":
                    toks = nd.R[nd.R["won"] == 1]["jokers_end"]
                else:
                    toks = nd.F[nd.F["ante"] == pt]["jokers"]
                for cname, cls in HELD_CLASSES:
                    p, h = prop_ci([_held(t, cls) for t in toks])
                    rows.append(dict(set=tag, net=nd.name, point=str(pt), cls=cname, runs=len(toks),
                                     share=round(p, 4), ci95=round(h, 4)))
                rows.append(dict(set=tag, net=nd.name, point=str(pt), cls="n_jokers_mean", runs=len(toks),
                                 share=round(float(np.mean([len(_keys(t)) for t in toks])) if len(toks) else float("nan"), 3),
                                 ci95=float("nan")))
    JH = pd.DataFrame(rows)
    JH.to_csv(td / "jokers_held.csv", index=False)
    for tag, points in (("gold", ("3", "4", "5", "last", "end_wins")), ("white_endless", ("4", "9", "11", "last"))):
        P(f"\n== share of runs holding >= 1 joker of a class (%, +/- 95%), {tag}; points = start of ante N / start of "
          "the last blind played or skipped (last) / the winning board (end_wins) ==")
        hdr = "class".ljust(14) + "".join(f"{nm + ' @' + pt:>20}" for pt in points for nm in names)
        P(hdr)
        for cname in [c for c, _ in HELD_CLASSES] + ["n_jokers_mean"]:
            line = cname.ljust(14)
            for pt in points:
                for nm in names:
                    y = JH[(JH["set"] == tag) & (JH["net"] == nm) & (JH["point"] == pt) & (JH["cls"] == cname)]
                    if cname == "n_jokers_mean":
                        line += f"{y['share'].iloc[0]:>20.2f}"
                    else:
                        line += f"{fmt_ci(float(y['share'].iloc[0]), float(y['ci95'].iloc[0])):>20}"
            P(line)
        line = "runs".ljust(14)
        for pt in points:
            for nm in names:
                y = JH[(JH["set"] == tag) & (JH["net"] == nm) & (JH["point"] == pt)]
                line += f"{int(y['runs'].iloc[0]):>20}"
        P(line)
    P("  reward effect (v6a - v5b) and training effect (v5b - v5a), Gold, share holding (pp, * = beyond the 95% interval):")
    for pt in ("3", "4", "5", "last"):
        for cname in ("xmult", "copier", "retrigger", "scaling", "strong"):
            v = {nm: JH[(JH["set"] == "gold") & (JH["net"] == nm) & (JH["point"] == pt) & (JH["cls"] == cname)]
                 for nm in names}
            pr = {nm: (float(v[nm]["share"].iloc[0]), float(v[nm]["ci95"].iloc[0])) for nm in names}
            if len(names) == 3:
                P(f"    @{pt:4s} {cname:10s} reward {diff_str(pr[names[1]], pr[names[0]])}   training {diff_str(pr[names[2]], pr[names[1]])}")

    # ---- 4. jokers bought / picked / sold -------------------------------------------------------------
    rows = []
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            bought = collections.Counter(k for s in nd.S["jokers_bought"] for k in _keys(s))
            sold = collections.Counter(k for c in ("jokers_sold", "jokers_sold_outside") for s in nd.S[c] for k in _keys(s))
            picked = collections.Counter(k for s in nd.R["picks"] for _, k in _ante_items(s) if k.startswith("j_"))
            runs_buy = collections.Counter()
            for sd, g in nd.S.groupby("seed"):
                for k in {k for s in g["jokers_bought"] for k in _keys(s)}:
                    runs_buy[k] += 1
            for k in set(bought) | set(sold) | set(picked):
                rows.append(dict(set=tag, net=nd.name, joker=k, cls=joker_class(k),
                                 bought_per_1000=round(1000 * bought[k] / nd.n, 1),
                                 runs_buying_pct=round(100 * runs_buy[k] / nd.n, 2),
                                 picked_per_1000=round(1000 * picked[k] / nd.n, 1),
                                 sold_per_1000=round(1000 * sold[k] / nd.n, 1)))
    JB = pd.DataFrame(rows).sort_values(["set", "net", "bought_per_1000"], ascending=[True, True, False])
    JB.to_csv(td / "jokers_bought.csv", index=False)
    for tag in ("gold", "white_endless"):
        P(f"\n== ten most bought jokers per 1,000 runs, {tag} (class; runs buying it %) ==")
        for nm in names:
            y = JB[(JB["set"] == tag) & (JB["net"] == nm)].head(10)
            P(f"  {nm}: " + ", ".join(f"{r.joker[2:]} {r.bought_per_1000:.0f} ({r.cls}; {r.runs_buying_pct:.0f}%)"
                                      for r in y.itertuples()))
        P(f"  buys per run by class, {tag}:")
        for nm in names:
            y = JB[(JB["set"] == tag) & (JB["net"] == nm)]
            tot = y["bought_per_1000"].sum()
            P(f"    {nm}: total {tot / 1000:.2f}/run; " + ", ".join(
                f"{c} {y[y['cls'] == c]['bought_per_1000'].sum() / 1000:.2f} ({100 * y[y['cls'] == c]['bought_per_1000'].sum() / max(tot, 1):.0f}%)"
                for c in CLASS_ORDER))
    # biggest per-joker differences in runs buying it, with a 95% interval (independent proportions)
    P("\n== jokers whose buying changed most, Gold, share of runs buying it at least once (pp; * = beyond 95%) ==")
    for a, b, lab in ((names[2], names[0], "v6a vs v5a (both changes)"), (names[1], names[0], "v6a vs v5b (reward)"),
                      (names[2], names[1], "v5b vs v5a (training)")):
        ya = JB[(JB["set"] == "gold") & (JB["net"] == a)].set_index("joker")["runs_buying_pct"]
        yb = JB[(JB["set"] == "gold") & (JB["net"] == b)].set_index("joker")["runs_buying_pct"]
        ks = sorted(set(ya.index) | set(yb.index))
        dd = []
        for k in ks:
            pa, pb = ya.get(k, 0) / 100, yb.get(k, 0) / 100
            na, nb = len(G[names.index(a)].R), len(G[names.index(b)].R)
            h = 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb + 1e-12)
            dd.append((pb - pa, h, k))
        dd.sort()
        P(f"  {lab}: more: " + ", ".join(f"{k[2:]} {100 * d:+.1f}{' *' if abs(d) > h else ''}" for d, h, k in dd[::-1][:8]))
        P(f"  {' ' * len(lab)}  less: " + ", ".join(f"{k[2:]} {100 * d:+.1f}{' *' if abs(d) > h else ''}" for d, h, k in dd[:8]))

    # ---- 5. economy ---------------------------------------------------------------------------------
    rows = []
    for tag, nets, antes in (("gold", G, range(1, 9)), ("white_endless", W, range(1, 13))):
        for nd in nets:
            S = AU._cum_spend(nd.S)
            C = nd.B[nd.B["outcome"] == "cleared"]
            for a in antes:
                g = nd.F[nd.F["ante"] == a]
                s = S[S["ante"] == a]
                c = C[C["ante"] == a]
                if not len(g):
                    continue
                nsold = s["jokers_sold"].map(lambda x: len(_keys(x))) + s["jokers_sold_outside"].map(lambda x: len(_keys(x)))
                rows.append(dict(set=tag, net=nd.name, ante=a, alive=len(g),
                                 dollars_mean=round(g["dollars_at_start"].mean(), 2),
                                 dollars_median=float(g["dollars_at_start"].median()),
                                 interest_per_round=round(c["interest_earned"].mean(), 2) if len(c) else float("nan"),
                                 payout_per_round=round(c["payout_total"].mean(), 2) if len(c) else float("nan"),
                                 shops=len(s), spend_per_shop=round(s["spend_total"].mean(), 2) if len(s) else float("nan"),
                                 rerolls_per_shop=round(s["rerolls"].mean(), 3) if len(s) else float("nan"),
                                 jokers_sold_per_shop=round(nsold.mean(), 3) if len(s) else float("nan"),
                                 sell_income_per_shop=round(s["sell_income"].mean(), 2) if len(s) else float("nan"),
                                 exit_ge25=round((s["dollars_out"] >= 25).mean(), 3) if len(s) else float("nan")))
    EC = pd.DataFrame(rows)
    EC.to_csv(td / "economy_by_ante.csv", index=False)
    P("\n== economy by ante (start-of-ante dollars; interest / payout per cleared round; per shop visit) ==")
    P(EC.to_string(index=False))
    # dollars at the start of ante 2..5 with intervals: reward and training effects
    P("  dollars at the start of the ante, mean +/- 95% (Gold):")
    for a in (2, 3, 4, 5, 6):
        v = {nd.name: mean_ci(nd.F[nd.F["ante"] == a]["dollars_at_start"]) for nd in G}
        P(f"    ante {a}: " + "  ".join(f"{nm} {fmt_ci(*v[nm], pct=False)}" for nm in names)
          + f"   reward {diff_str(v[names[1]], v[names[0]], pct=False)}  training {diff_str(v[names[2]], v[names[1]], pct=False)}")
    rows = []
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            runs_v = collections.defaultdict(set)
            for sd, vv in zip(nd.S["seed"], nd.S["vouchers_bought"]):
                for k in _keys(vv):
                    runs_v[k].add(sd)
            for k, ss in runs_v.items():
                rows.append(dict(set=tag, net=nd.name, voucher=k, runs_pct=round(100 * len(ss) / nd.n, 2)))
    VO = pd.DataFrame(rows).sort_values(["set", "net", "runs_pct"], ascending=[True, True, False])
    VO.to_csv(td / "vouchers.csv", index=False)
    for tag in ("gold", "white_endless"):
        P(f"\n== vouchers: share of runs buying (%), {tag} ==")
        for nm in names:
            y = VO[(VO["set"] == tag) & (VO["net"] == nm)].head(10)
            P(f"  {nm}: " + ", ".join(f"{r.voucher[2:]} {r.runs_pct:.1f}" for r in y.itertuples()))
    # consumables used
    rows = []
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            used = collections.Counter(k for s in nd.R["uses"] for _, k in _ante_items(s))
            picked = collections.Counter(k for s in nd.R["picks"] for _, k in _ante_items(s) if k.startswith("c_"))
            for k in set(used) | set(picked):
                rows.append(dict(set=tag, net=nd.name, key=k, used_per_run=round(used[k] / nd.n, 3),
                                 picked_per_run=round(picked[k] / nd.n, 3)))
    CU = pd.DataFrame(rows)
    CU["total_per_run"] = CU["used_per_run"] + CU["picked_per_run"]
    CU = CU.sort_values(["set", "net", "total_per_run"], ascending=[True, True, False])
    CU.to_csv(td / "consumables.csv", index=False)
    PLANET_HAND = {"c_pluto": "High Card", "c_mercury": "Pair", "c_uranus": "Two Pair", "c_venus": "Three of a Kind",
                   "c_saturn": "Straight", "c_jupiter": "Flush", "c_earth": "Full House", "c_mars": "Four of a Kind",
                   "c_neptune": "Straight Flush", "c_planet_x": "Five of a Kind", "c_ceres": "Flush House",
                   "c_eris": "Flush Five"}
    for tag in ("gold", "white_endless"):
        P(f"\n== consumables per run (used from the slots or bought-and-used + picked from packs), {tag} ==")
        for nm in names:
            y = CU[(CU["set"] == tag) & (CU["net"] == nm)]
            pl = y[y["key"].isin(PLANET_HAND)]
            tot = pl["total_per_run"].sum()
            P(f"  {nm}: planets {tot:.2f}/run: " + ", ".join(
                f"{PLANET_HAND[r.key]} {r.total_per_run:.2f}" for r in pl.head(6).itertuples())
              + f" | Mercury (Pair) share of planets {100 * pl[pl['key'] == 'c_mercury']['total_per_run'].sum() / max(tot, 1e-9):.0f}%")
            other = y[~y["key"].isin(PLANET_HAND)].head(8)
            P(f"      tarots / spectrals: " + ", ".join(f"{r.key[2:]} {r.total_per_run:.2f}" for r in other.itertuples()))

    # ---- 6. risk: antes 1-3 at Gold --------------------------------------------------------------------
    P("\n== Gold, antes 1-3: what happens early (per run unless stated; mean +/- 95%) ==")
    rows = []
    for nd in G:
        R, B, S = nd.R, nd.B, AU._cum_spend(nd.S)
        idx = R.set_index("seed")
        early = S[S["ante"] <= 3].groupby("seed")
        per = pd.DataFrame(index=R["seed"])
        per["spend"] = early["spend_total"].sum()
        per["spend_jokers"] = early["spend_jokers"].sum()
        per["spend_packs"] = early["spend_packs"].sum()
        per["rerolls"] = early["rerolls"].sum()
        per["jokers_bought"] = early["jokers_bought"].apply(lambda c: sum(len(_keys(x)) for x in c))
        per["packs"] = early["packs_opened"].apply(lambda c: sum(len(_keys(x)) for x in c))
        per["sold"] = early["jokers_sold"].apply(lambda c: sum(len(_keys(x)) for x in c)) +             early["jokers_sold_outside"].apply(lambda c: sum(len(_keys(x)) for x in c))
        per = per.fillna(0)
        sk = B[(B["ante"] <= 3) & (B["outcome"] == "skipped")].groupby("seed").size()
        per["skips"] = sk.reindex(per.index).fillna(0)
        per["dead_by_3"] = ((idx["won"] == 0) & (idx["final_ante"] <= 3)).astype(int)
        m = {c: mean_ci(per[c]) for c in per.columns}
        F = nd.F
        for a in (2, 3, 4):
            g = F[F["ante"] == a]
            m[f"$ at a{a}"] = mean_ci(g["dollars_at_start"])
            m[f"jokers at a{a}"] = mean_ci(g["n_jokers"])
        rows.append((nd.name, m))
        # first joker bought
    keys0 = list(rows[0][1])
    P("metric".ljust(16) + "".join(f"{nm:>18}" for nm in names) + f"{'reward v6a-v5b':>22}{'training v5b-v5a':>22}")
    for k in keys0:
        vals = [r[1][k] for r in rows]
        pct = k == "dead_by_3"
        P(k.ljust(16) + "".join(f"{fmt_ci(*v, pct=pct, d=2 if not pct else 1):>18}" for v in vals)
          + f"{diff_str(vals[1], vals[0], pct=pct, d=2 if not pct else 1):>22}{diff_str(vals[2], vals[1], pct=pct, d=2 if not pct else 1):>22}")
    # first joker class and the board at the start of ante 3
    P("  class of the first joker bought (share of runs buying any joker):")
    for nd in G:
        first = {}
        for sd, jb in zip(nd.S["seed"], nd.S["jokers_bought"]):
            if sd not in first:
                ks = _keys(jb)
                if ks:
                    first[sd] = ks[0]
        c = collections.Counter(joker_class(k) for k in first.values())
        top = collections.Counter(first.values()).most_common(6)
        P(f"    {nd.name}: " + ", ".join(f"{cl} {100 * c[cl] / max(len(first), 1):.0f}%" for cl in CLASS_ORDER if c[cl])
          + " | most common first buys: " + ", ".join(f"{k[2:]} {v}" for k, v in top))
    P("  where early deaths happen (losses at antes 1-3, per 1,000 runs, by blind kind):")
    for nd in G:
        last = nd.B.sort_values(["seed", "row"]).groupby("seed").tail(1)
        lost = last[(last["outcome"] == "lost") & (last["ante"] <= 3)]
        bykind = lost["kind"].value_counts()
        bosses = lost[lost["kind"] == "boss"]["blind_key"].value_counts().head(5)
        P(f"    {nd.name}: {1000 * len(lost) / nd.n:.0f} ({', '.join(f'{k} {1000 * v / nd.n:.0f}' for k, v in bykind.items())}); "
          f"median score/req of the lost blind {lost['score_over_req'].median():.2f}; bosses: "
          + ", ".join(f"{k[3:]} {v}" for k, v in bosses.items()))
    P("  skips by ante (share of Small / Big blinds reached that were skipped) and the tags taken:")
    for nd in G:
        X = nd.B[nd.B["kind"].isin(["small", "big"])]
        sk = X[X["outcome"] == "skipped"]
        P(f"    {nd.name}: skipped {len(sk)} of {len(X)} ({100 * len(sk) / max(len(X), 1):.2f}%); by ante "
          + ", ".join(f"a{a} {v}" for a, v in sk["ante"].value_counts().sort_index().items())
          + "; tags " + ", ".join(f"{k[4:]} {v}" for k, v in sk["skip_tag"].value_counts().head(6).items()))

    # ---- 7. wins at Gold --------------------------------------------------------------------------------
    P("\n== Gold wins: what a winning run looks like ==")
    for nd in G:
        Wr = nd.R[nd.R["won"] == 1]
        held = collections.Counter(k for s in Wr["jokers_end"] for k in set(_keys(s)))
        lv = np.array([[int(v) for v in s.split(";")] for s in Wr["levels_end"] if s])
        topl = collections.Counter(AU.HAND_NAMES[int(np.argmax(r))] for r in lv)
        P(f"  {nd.name}: {len(Wr)} wins; jokers at the end {np.mean([len(_keys(s)) for s in Wr['jokers_end']]):.2f}; "
          f"Pair level at the end {lv[:, AU.HAND_NAMES.index('Pair')].mean():.2f}, max level {lv.max(1).mean():.2f}; "
          f"most-levelled hand: " + ", ".join(f"{k} {100 * v / len(lv):.0f}%" for k, v in topl.most_common(4)))
        P("      held at the win (share of wins): " + ", ".join(f"{k[2:]} {100 * v / len(Wr):.0f}% ({joker_class(k)})"
                                                          for k, v in held.most_common(12)))

    # ---- 8. depth at White ----------------------------------------------------------------------------
    P("\n== White, played on after the win: what deep runs hold and play ==")
    pooled = []
    for nd in W:
        R = nd.R
        won = R[R["won"] == 1]
        for lab, a_set, b_set in (("reach ante 11 (final >= 11) vs won but final <= 10",
                                   won[won["final_ante"] >= 11], won[won["final_ante"] <= 10]),
                                  ("reach ante 12 (final >= 12) vs won but final <= 11",
                                   won[won["final_ante"] >= 12], won[won["final_ante"] <= 11])):
            P(f"  {nd.name}: {lab}: n {len(a_set)} vs {len(b_set)}")
            if len(a_set) < 3:
                continue
            for cname, cls in HELD_CLASSES[:5]:
                pa, pb = prop_ci([_held(t, cls) for t in a_set["jokers_lastblind"]]), prop_ci([_held(t, cls) for t in b_set["jokers_lastblind"]])
                P(f"      holds {cname:9s} at the last blind: {fmt_ci(*pa)} vs {fmt_ci(*pb)}   diff {diff_str(pb, pa)}")
            # the board at the start of ante 9 (just after the win)
            F9 = nd.F[nd.F["ante"] == 9].set_index("seed")
            for cname, cls in HELD_CLASSES[:5]:
                ta = [F9.loc[s, "jokers"] for s in a_set["seed"] if s in F9.index]
                tb = [F9.loc[s, "jokers"] for s in b_set["seed"] if s in F9.index]
                pa, pb = prop_ci([_held(t, cls) for t in ta]), prop_ci([_held(t, cls) for t in tb])
                P(f"      holds {cname:9s} at ante 9 start: {fmt_ci(*pa)} vs {fmt_ci(*pb)}   diff {diff_str(pb, pa)}")
            ha = collections.Counter(k for s in a_set["jokers_lastblind"] for k in set(_keys(s)))
            hb = collections.Counter(k for s in b_set["jokers_lastblind"] for k in set(_keys(s)))
            lift = sorted(((ha[k] / len(a_set) - hb[k] / max(len(b_set), 1), k) for k in set(ha) | set(hb)), reverse=True)
            P("      held at the start of the last blind, most over-represented in the deep group (pp): "
              + ", ".join(f"{k[2:]} {100 * d:+.0f} ({100 * ha[k] / len(a_set):.0f}% vs {100 * hb[k] / max(len(b_set), 1):.0f}%)" for d, k in lift[:8]))
            P("      ... most under-represented: " + ", ".join(f"{k[2:]} {100 * d:+.0f}" for d, k in lift[::-1][:6]))
            for grp, sel in (("deep", a_set), ("other", b_set)):
                per, _ = nd.hand_counts(9, 99, set(sel["seed"]))
                tot = collections.Counter()
                for s in per:
                    tot.update(per[s])
                n_ = sum(tot.values())
                P(f"      hands played at ante >= 9, {grp}: " + ", ".join(f"{h} {100 * v / max(n_, 1):.0f}%" for h, v in tot.most_common(5))
                  + f" (n plays {n_})")
            lva = np.array([[int(v) for v in s.split(";")] for s in a_set["levels_end"] if s])
            lvb = np.array([[int(v) for v in s.split(";")] for s in b_set["levels_end"] if s])
            P(f"      levels at the end: Pair {lva[:, 10].mean():.1f} vs {lvb[:, 10].mean():.1f}; max {lva.max(1).mean():.1f} vs "
              f"{lvb.max(1).mean():.1f}; sum {lva.sum(1).mean():.1f} vs {lvb.sum(1).mean():.1f}")
        pooled.append(nd)

    # ---- 8a. selection control at Gold: the seeds alive at ante 5 under every net --------------------
    common = set.intersection(*[set(nd.B[nd.B["ante"] >= 5]["seed"]) for nd in G])
    P(f"\n== Gold, the {len(common)} seeds alive at ante 5 under every net (removes the survivor selection) ==")
    for nd in G:
        parts = []
        for lo, hi in ((3, 4), (5, 6)):
            per, _ = nd.hand_counts(lo, hi, common)
            runs_ = list(per)
            parts.append(f"Pair share a{lo}-{hi} " + fmt_ci(*share_ci([per[s]["Pair"] for s in runs_],
                                                                      [sum(per[s].values()) for s in runs_])))
        F4 = nd.F[(nd.F["ante"] == 4) & nd.F["seed"].isin(common)]
        for cname, cls in (("xmult", XMULT), ("scaling", SCALING), ("flat_chips", FLAT_CHIPS)):
            parts.append(f"{cname} held at a4 " + fmt_ci(*prop_ci([_held(t, cls) for t in F4["jokers"]])))
        lv = np.array([[int(v) for v in s.split(";")] for s in F4["levels"]])
        parts.append(f"Pair level at a4 {lv[:, AU.HAND_NAMES.index('Pair')].mean():.2f}")
        P(f"  {nd.name}: " + "; ".join(parts))

    # ---- 8a'. Standard packs (playing cards added to the deck) ----------------------------------------
    P("\n== Standard packs opened and playing cards picked (per run) ==")
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            std = nd.S["packs_opened"].map(lambda s: sum(1 for k in _keys(s) if k.startswith("p_standard")))
            std = std.groupby(nd.S["seed"]).sum().reindex(nd.R["seed"]).fillna(0).to_numpy()
            cards = nd.R["picks"].map(lambda s: sum(1 for _, k in _ante_items(s) if not k.startswith(("j_", "c_")) or k == "c_base")).to_numpy()
            holo = set(nd.S[nd.S["jokers_bought"].str.contains("j_hologram")]["seed"])
            hm = nd.R["seed"].isin(holo).to_numpy()
            P(f"  {tag:14s} {nd.name}: Standard packs {fmt_ci(*mean_ci(std), pct=False, d=2)}; cards picked "
              f"{fmt_ci(*mean_ci(cards), pct=False, d=2)} (runs that bought Hologram: {cards[hm].mean() if hm.any() else float('nan'):.2f} "
              f"over {int(hm.sum())} runs; others {cards[~hm].mean():.2f})")

    # ---- 8b. the losing blind: board at its start vs at the last decision --------------------------------
    P("\n== losses: jokers held at the last decision vs the most held over the last 4 blind rows (selling out before dying) ==")
    rows = []
    for tag, nets in (("gold", G), ("white_endless", W)):
        for nd in nets:
            R = nd.R
            L = R[(R["truncated"] == 0) & ((R["won"] == 0) | (R["endless"] == 1))]
            nb = L["peak_jokers_last4"]
            ne = L["jokers_end"].map(lambda s: len(_keys(s)))
            fewer = (ne < nb).to_numpy()
            none_left = ((ne <= 1) & (nb >= 3)).to_numpy()
            for grp, sel in (("all losses", np.ones(len(L), bool)), ("final ante <= 4", (L["final_ante"] <= 4).to_numpy()),
                             ("final ante 5-8", ((L["final_ante"] >= 5) & (L["final_ante"] <= 8)).to_numpy()),
                             ("final ante >= 9", (L["final_ante"] >= 9).to_numpy())):
                if not sel.sum():
                    continue
                p1, p2 = prop_ci(fewer[sel]), prop_ci(none_left[sel])
                rows.append(dict(set=tag, net=nd.name, group=grp, n=int(sel.sum()),
                                 peak_jokers_last4_blinds=round(float(nb[sel].mean()), 2), jokers_at_end=round(float(ne[sel].mean()), 2),
                                 share_fewer=round(p1[0], 4), ci_fewer=round(p1[1], 4),
                                 share_end_le1_from_ge3=round(p2[0], 4), ci_le1=round(p2[1], 4)))
    GU = pd.DataFrame(rows)
    GU.to_csv(td / "losing_blind_board.csv", index=False)
    P(GU.to_string(index=False))
    P("  Gold losses at antes 1-4: when the board shrank, and how far short the lost blind fell:")
    for nd in G:
        Bs = nd.B.sort_values(["seed", "row"])
        last = Bs.groupby("seed").tail(1).set_index("seed")
        L = nd.R[(nd.R["won"] == 0) & (nd.R["final_ante"] <= 4)].set_index("seed")
        nb = last.loc[L.index, "n_jokers"].astype(int)
        pk = L["peak_jokers_last4"]
        ne = L["jokers_end"].map(lambda s: len(_keys(s)))
        q = pd.to_numeric(last.loc[L.index, "score_over_req"], errors="coerce").quantile([.25, .5, .75])
        P(f"    {nd.name}: n {len(L)}; board at the losing blind's start < peak over the last 4 blinds "
          f"{fmt_ci(*prop_ci((nb < pk).to_numpy()))}; fewer at the end than at that start {fmt_ci(*prop_ci((ne < nb).to_numpy()))}; "
          f"score / requirement of the lost blind quartiles {q.iloc[0]:.2f} / {q.iloc[1]:.2f} / {q.iloc[2]:.2f}")
    P("  Gold: losses by final ante, and which seeds each net wins:")
    won = {nd.name: set(nd.R[nd.R["won"] == 1]["seed"]) for nd in G}
    for nd in G:
        h = nd.R[nd.R["won"] == 0]["final_ante"].value_counts().sort_index()
        P(f"    {nd.name}: wins {len(won[nd.name])}; losses by final ante " + " / ".join(f"a{a} {v}" for a, v in h.items()))
    if len(names) == 3:
        a, c = won[names[0]], won[names[2]]
        P(f"    {names[0]} and {names[2]} both win {len(a & c)}; only {names[0]} {len(a - c)}; only {names[2]} {len(c - a)}")

    # ---- 9. revision-5 actions --------------------------------------------------------------------------
    P("\n== revision-5 actions and the action mix ==")
    rows = []
    for tag, nets, dirs in (("gold", G, [g for _, g, _ in specs]), ("white_endless", W, [w for _, _, w in specs])):
        for nd, d in zip(nets, dirs):
            st = json.loads((Path(d) / "stats.json").read_text())
            ah = st.get("action_hist", {})
            tot = sum(ah.values())
            death = sum(1 for s in nd.R["uses"] for _, k in _ante_items(s) if k == "c_death") + \
                sum(1 for s in nd.R["picks"] for _, k in _ante_items(s) if k == "c_death")
            r = dict(set=tag, net=nd.name, runs=nd.n, boss_rerolls=int(nd.R["boss_rerolls"].sum()),
                     runs_with_boss_reroll=int((nd.R["boss_rerolls"] > 0).sum()), reaches=int(nd.R["reaches"].sum()),
                     runs_with_reach=int((nd.R["reaches"] > 0).sum()), move_joker=int(nd.R["moves"].sum()),
                     death_uses=death, actions=tot)
            for k in ("play", "discard", "reroll", "skip_blind", "sell_joker", "buy", "open_pack", "use_consumable"):
                r[f"share_{k}"] = round(ah.get(k, 0) / max(tot, 1), 4)
            rows.append(r)
    RA = pd.DataFrame(rows)
    RA.to_csv(td / "rev5_actions.csv", index=False)
    P(RA.to_string(index=False))
    text = "\n".join(out)
    (td / "report.txt").write_text(text + "\n", encoding="utf-8")
    log(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--endless", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--rows", default="", help="committed evalkit rows CSV to validate the outcomes against")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--torch-threads", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--device", default="cpu", choices=["cpu"])
    ap.add_argument("--validate-rows", default="", metavar="DIR")
    ap.add_argument("--analyse", nargs="+", metavar="NAME=GOLD_DIR,WHITE_ENDLESS_DIR",
                    help="compare nets; order: the new net, its control, the parent (reward = 1st - 2nd, training = 2nd - 3rd)")
    ap.add_argument("--tables-dir", default="")
    args = ap.parse_args()
    if args.analyse:
        specs = []
        for s in args.analyse:
            nm, ds = s.split("=", 1)
            g, w = ds.split(",")
            specs.append((nm, g, w))
        analyse(specs, args.tables_dir)
        return 0
    if args.validate_rows:
        print(validate_rows(args.validate_rows, args.rows))
        return 0
    if not args.ckpt or not args.out_dir:
        ap.error("--ckpt and --out-dir are required")
    main_collect(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
