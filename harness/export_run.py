"""export_run.py -- play one run with the net (greedy, CPU, simulator only) and write
the full PLAYER-VISIBLE state at every decision, plus the move and its result, to one
JSON file that harness/viewer/run_inspector.html steps through.

    export_run.py --seed BLK00002 --stake GOLD --deck BLACK --unlock fresh \
                  --ckpt SP_320M.pt --out BLK00002.json

It reuses watch_play.py (the same Brain: packed one-lane net path, move guard, fallback;
the same lockstep engine dump and the same move wording) and plays exactly the
`watch_play.py --dry-run` run of the same settings. No game is started or contacted.

What a record holds (see `step_record`): screen, ante / round, blind and its rule, score
against the requirement, money, hands and discards, the hand in order, jokers (name, edition,
stickers, sell value, the counter the card shows), consumables, owned vouchers, hand levels,
the draw pile as a rank x suit composition, shop / pack contents with prices, the skip tags
offered at blind select, the move in words, its result and the net's value estimate.

Hidden information is never exported: a face-down card is a blank tile (its rank, suit,
enhancement, edition and seal are dropped); the draw pile is a composition (never an order)
and, exactly like the net's observation, folds the face-down hand cards back in; the next
boss and the next skip tags stay out of the post-boss shop; the future shop is never read.

Not reachable through the Python API (left out, not guessed): the skip tags the player holds,
the poker hand types already played this round (The Eye / The Mouth), The Ox's most played
hand, the discard pile (derivable from the pile and the hand, so not stored), the money
breakdown of the cash-out screen, and the per-card scoring detail of a play (only hand type,
chips, mult and score come back).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import watch_play as wp  # noqa: E402
from evalkit import eval_env_extra, load_policy  # noqa: E402

be = wp.be
rc = wp.rc

SCHEMA = 1
RANK_ORDER = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
SUIT_ORDER = ["S", "H", "C", "D"]
FACE_DOWN_TEXT = "a face-down card"

SCREEN = {"BLIND_SELECT": "blind_select", "SELECTING_HAND": "play", "ROUND_EVAL": "cash_out",
          "SHOP": "shop", "GAME_OVER": "over", "TAROT_PACK": "pack", "PLANET_PACK": "pack",
          "SPECTRAL_PACK": "pack", "STANDARD_PACK": "pack", "BUFFOON_PACK": "pack",
          "PACK_OPEN": "pack"}

# Short paraphrases of the boss blinds' rules (facts, own wording).
BOSS_RULE = {
    "The Hook": "Discards 2 random cards from your hand after every hand played",
    "The Ox": "Playing your most played hand type sets your money to $0",
    "The House": "The first hand is drawn face down",
    "The Wall": "Very large requirement",
    "The Wheel": "About 1 in 7 cards is drawn face down",
    "The Arm": "Playing a hand lowers that hand type's level by 1",
    "The Club": "All Clubs are debuffed",
    "The Fish": "Cards drawn after a hand is played come face down",
    "The Psychic": "Hands must contain 5 cards",
    "The Goad": "All Spades are debuffed",
    "The Water": "Starts with 0 discards",
    "The Window": "All Diamonds are debuffed",
    "The Manacle": "Hand size is 1 smaller",
    "The Eye": "Every hand type can be played only once",
    "The Mouth": "Only one hand type may be played this round",
    "The Plant": "Face cards are debuffed",
    "The Serpent": "After a play or discard, always draw 3 cards",
    "The Pillar": "Cards played earlier this ante are debuffed",
    "The Needle": "Only 1 hand to play",
    "The Head": "All Hearts are debuffed",
    "The Tooth": "Lose $1 for every card played",
    "The Flint": "Base chips and mult are halved",
    "The Mark": "Face cards are drawn face down",
    "Amber Acorn": "Jokers are flipped and shuffled",
    "Verdant Leaf": "All cards are debuffed until a joker is sold",
    "Violet Vessel": "Very large requirement",
    "Crimson Heart": "One random joker is disabled each hand",
    "Cerulean Bell": "One card is always forced into the selection",
}
NO_RULE_BLINDS = {"Small Blind", "Big Blind"}

SECRET_HANDS = {"Five of a Kind", "Flush House", "Flush Five"}

# ---------------------------------------------------------------------------
# Joker counters: what the card itself shows. (field, label format); fields are the
# engine's ability scalars as the net's observation carries them (log2-scaled there,
# decoded below). Only jokers whose number MOVES during a run are listed; static
# configuration (a flat +4 Mult) is not a counter.
# ---------------------------------------------------------------------------

TALLY = {"j_steel_joker": "Steel cards", "j_stone": "Stone cards", "j_cloud_9": "Nines",
         "j_drivers_license": "Enhanced cards"}
_F = {"mult": 8, "t_mult": 9, "t_chips": 10, "x_mult": 11, "chips": 12, "extra": 13}
COUNTER = {
    "j_ride_the_bus": ("mult", "+{} Mult"), "j_green_joker": ("mult", "+{} Mult"),
    "j_red_card": ("mult", "+{} Mult"), "j_flash": ("mult", "+{} Mult"),
    "j_trousers": ("mult", "+{} Mult"), "j_ceremonial": ("mult", "+{} Mult"),
    "j_popcorn": ("mult", "+{} Mult"), "j_swashbuckler": ("mult", "+{} Mult"),
    "j_hologram": ("x_mult", "X{}"), "j_constellation": ("x_mult", "X{}"),
    "j_glass": ("x_mult", "X{}"), "j_vampire": ("x_mult", "X{}"),
    "j_madness": ("x_mult", "X{}"), "j_campfire": ("x_mult", "X{}"),
    "j_obelisk": ("x_mult", "X{}"), "j_lucky_cat": ("x_mult", "X{}"),
    "j_caino": ("x_mult", "X{}"), "j_hit_the_road": ("x_mult", "X{}"),
    "j_throwback": ("x_mult", "X{}"), "j_ramen": ("x_mult", "X{}"),
    "j_yorick": ("x_mult", "X{}"),
    "j_square": ("chips", "+{} Chips"), "j_runner": ("chips", "+{} Chips"),
    "j_ice_cream": ("chips", "+{} Chips"), "j_castle": ("chips", "+{} Chips"), "j_wee": ("chips", "+{} Chips"),
    "j_selzer": ("extra", "{} hands left"), "j_turtle_bean": ("extra", "+{} hand size"),
    "j_rocket": ("chips", "${} per round"),
}


def _dec(v: float) -> float:
    """Inverse of spec::l2 (sign(x) * log2(1 + |x|))."""
    v = float(v)
    return 0.0 if v == 0 else float(np.sign(v) * (2.0 ** abs(v) - 1.0))


def _num(x: float) -> str:
    x = round(x, 3)
    return str(int(x)) if x == int(x) else f"{x:g}"


_RANK_OF_ID = {2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J",
               12: "Q", 13: "K", 14: "A"}
HAND_NAMES = ["Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind", "Full House",
              "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card"]   # HandType::index order


def _suit(v: float) -> str:
    return "SHCD"[max(0, min(3, int(round(float(v) * 4)) - 1))].translate(
        str.maketrans("SHCD", "♠♥♣♦"))


def joker_counters(keys: list[str], obs: dict) -> list[str | None]:
    """The counter text the card shows, per owned joker (None = nothing worth showing)."""
    jr = np.asarray(obs["jokers"])
    jx = np.asarray(obs["jokers_x"])
    gx = np.asarray(obs["g_x"])
    out: list[str | None] = []
    for i, key in enumerate(keys):
        txt = None
        if i < jr.shape[0]:
            if key in COUNTER:
                field, fmt = COUNTER[key]
                val = _dec(jr[i][_F[field]])
                if field == "x_mult" and abs(val - 1.0) < 1e-9 and key != "j_throwback":
                    txt = None     # still at its base: nothing to show yet
                else:
                    txt = fmt.format(_num(val))
            elif key == "j_loyalty_card":
                n_left = int(round(float(jx[i][0]) * 6))
                txt = f"{n_left} more hand{'' if n_left == 1 else 's'}" if n_left > 0 else "ready"
            elif key == "j_invisible":
                txt = f"{int(round(float(jx[i][1]) * 2))}/2 rounds"
            elif key in TALLY:
                txt = f"{TALLY[key]}: {int(round(float(jx[i][5]) * 16))}"
            elif key == "j_todo_list" and jx[i][3] > 0:
                idx = int(round(float(jx[i][3]) * 12)) - 1
                txt = HAND_NAMES[idx] if 0 <= idx < len(HAND_NAMES) else None
            elif key == "j_idol" and gx[13] > 0:
                txt = f"{_RANK_OF_ID.get(int(round(gx[13] * 13)) + 1, '?')}{_suit(gx[14])}"
            elif key == "j_mail" and gx[15] > 0:
                txt = f"{_RANK_OF_ID.get(int(round(gx[15] * 13)) + 1, '?')}s"
            elif key == "j_ancient" and gx[16] > 0:
                txt = _suit(gx[16])
        if key == "j_castle" and gx[17] > 0:
            txt = f"{txt + ', ' if txt else ''}{_suit(gx[17])}"
        out.append(txt)
    return out


# ---------------------------------------------------------------------------
# Cards and items
# ---------------------------------------------------------------------------

_ENH = {"BONUS": "Bonus", "MULT": "Mult", "WILD": "Wild", "GLASS": "Glass", "STEEL": "Steel",
        "STONE": "Stone", "GOLD": "Gold", "LUCKY": "Lucky"}


def _cap(s):
    return s.capitalize() if s else None


def parse_key(key: str) -> tuple[str, str]:
    suit, rank = key.split("_", 1)
    return suit, ("10" if rank == "T" else rank)


def card_json(c: dict) -> dict:
    """A hand card; a face-down card keeps only its slot (and a debuff flag, which the
    game does not show on a face-down card either, so that is dropped too)."""
    if c.get("hidden"):
        return {"fd": 1}
    s, r = parse_key(c["key"])
    d: dict = {"r": r, "s": s}
    if c.get("enhancement"):
        d["enh"] = _ENH.get(c["enhancement"], _cap(c["enhancement"]))
    if c.get("edition"):
        d["ed"] = _cap(c["edition"])
    if c.get("seal"):
        d["seal"] = _cap(c["seal"])
    if c.get("debuff"):
        d["dbf"] = 1
    return d


def gen_item(c: dict) -> dict:
    """A shop / pack item (joker, consumable, playing card, voucher, booster)."""
    center = c.get("center") or c.get("key") or ""
    key = c.get("key")
    d: dict = {}
    if key and key != center and wp._PLAYING_RE.match(key):
        d["kind"] = "card"
        d["card"] = card_json({"key": key, "enhancement": c.get("enhancement"),
                               "edition": c.get("edition"), "seal": c.get("seal")})
        d["name"] = wp.card_str(key)
    else:
        d["kind"] = ("joker" if center.startswith("j_") else
                     "pack" if center.startswith("p_") else
                     "voucher" if center.startswith("v_") else "consumable")
        d["name"] = wp.item_name(center)
        if c.get("edition"):
            d["ed"] = _cap(c["edition"])
    if c.get("cost") is not None:
        d["cost"] = int(c["cost"])
    for k in ("eternal", "perishable", "rental"):
        if c.get(k):
            d[k] = 1
    return d


def num_or_int(x):
    x = float(x)
    return int(x) if x == int(x) else round(x, 2)


# ---------------------------------------------------------------------------
# Draw pile composition
# ---------------------------------------------------------------------------


def pile_json(es: dict) -> dict:
    """Composition of the draw pile as the net sees it: the pile plus every face-down hand card
    folded back in (no order, no identity of the face-down cards). `n` is the true pile size."""
    keys = list(es.get("deck") or [])
    n_pile = len(keys)
    folded = [c for c in (es.get("hand") or []) if c.get("hidden")]
    # a face-down card has been removed from the pile: put its identity back (net's fold)
    cnt = Counter(keys)
    for c in folded:
        cnt[c["key"]] += 1
    grid = {s: [0] * 13 for s in SUIT_ORDER}
    for k, v in cnt.items():
        s, r = parse_key(k)
        grid[s][RANK_ORDER.index(r)] += v
    return {"n": n_pile, "folded": len(folded), "grid": [grid[s] for s in SUIT_ORDER]}


# ---------------------------------------------------------------------------
# Words and highlights
# ---------------------------------------------------------------------------


def safe_describe(a: dict, es: dict) -> str:
    """wp.describe, with face-down cards that are discarded / used on kept anonymous. A played
    face-down card is turned face up by the game, so a play keeps the identity."""
    t = int(a["type"])
    if t == wp.A_PLAY:
        return wp.describe(a, es)
    es2 = dict(es)
    es2["hand"] = [dict(c, key=FACE_DOWN_TEXT) if c.get("hidden") else c for c in es.get("hand") or []]
    return wp.describe(a, es2)


def highlights(a: dict, es: dict) -> dict:
    t = int(a["type"])
    hl: dict = {}
    if t in (wp.A_PLAY, wp.A_DISCARD):
        hl["hand"] = [int(i) for i in a["cards"]]
    elif t in (wp.A_USE, wp.A_PICK):
        if a.get("targets"):
            hl["hand"] = [int(i) for i in a["targets"]]
        if t == wp.A_USE:
            hl["cons"] = [int(a["index"])]
        else:
            hl["pack"] = [int(a["index"])]
    elif t == wp.A_SELL_J or t == wp.A_MOVE_J:
        hl["jokers"] = [int(a["index"])]
    elif t == wp.A_SELL_C:
        hl["cons"] = [int(a["index"])]
    elif t == wp.A_BUY:
        kind, k = wp.buy_target(int(a["index"]), es)
        hl["vouchers" if kind == "voucher" else "shop"] = [k]
    elif t == wp.A_BUY_USE:
        hl["shop"] = [int(a["index"])]
    elif t == wp.A_OPEN_PACK:
        hl["packs"] = [int(a["index"])]
    elif t == wp.A_SELECT or t == wp.A_SKIP:
        for i, k in enumerate(("small", "big", "boss")):
            if ((es.get("blinds") or {}).get(k) or {}).get("status") == "SELECT":
                hl["blind"] = i
    return hl


# ---------------------------------------------------------------------------
# One record
# ---------------------------------------------------------------------------


def step_record(n: int, es: dict, obs: dict, value: float) -> dict:
    state = es["state"]
    screen = SCREEN.get(state, state.lower())
    rec: dict = {
        "step": n, "screen": screen, "ante": int(es["ante"]), "round": int(es["round"]),
        "money": num_or_int(es["dollars"]), "hands": int(es["hands_left"]),
        "discards": int(es["discards_left"]), "hand_size": int(es["hand_size"]),
        "joker_slots": int(es["joker_slots"]), "cons_slots": int(es["consumable_slots"]),
        "value": round(float(value), 4),
    }
    if screen in ("play", "cash_out", "over") and es.get("blind"):
        b = es["blind"]
        nm = b["name"]
        rec["blind"] = {"name": nm, "req": num_or_int(b["chips"]), "score": num_or_int(es["chips"]),
                        "boss": nm not in NO_RULE_BLINDS}
        if nm in BOSS_RULE:
            rec["blind"]["rule"] = BOSS_RULE[nm]
    if screen == "blind_select":
        blinds = []
        for k in ("small", "big", "boss"):
            b = (es.get("blinds") or {}).get(k) or {}
            e = {"slot": k, "name": b.get("name"), "req": num_or_int(b.get("score", 0)),
                 "status": (b.get("status") or "").lower()}
            if b.get("tag"):
                e["tag"] = b["tag"]
            if k == "boss" and b.get("name") in BOSS_RULE:
                e["rule"] = BOSS_RULE[b["name"]]
            blinds.append(e)
        rec["blinds"] = blinds
    if es.get("hand"):
        rec["hand"] = [card_json(c) for c in es["hand"]]
    keys = [j["key"] for j in es.get("jokers") or []]
    counters = joker_counters(keys, obs)
    jokers = []
    for j, ctr in zip(es.get("jokers") or [], counters):
        d = {"name": wp.item_name(j["key"]), "sell": num_or_int(j.get("sell", 0))}
        if j.get("edition"):
            d["ed"] = _cap(j["edition"])
        if j.get("eternal"):
            d["eternal"] = 1
        if j.get("perishable"):
            d["perish"] = int(j["perishable"])
        if j.get("rental"):
            d["rental"] = 1
        if j.get("debuff"):
            d["dbf"] = 1
        if ctr:
            d["ctr"] = ctr
        jokers.append(d)
    rec["jokers"] = jokers
    rec["consumables"] = [{"name": wp.item_name(c["key"]), "sell": num_or_int(c.get("sell", 0))}
                          for c in es.get("consumables") or []]
    rec["vouchers"] = [wp.item_name(v) for v in es.get("used_vouchers") or []]
    rec["levels"] = {k: [int(v["level"]), int(v["played"]), num_or_int(v["chips"]), num_or_int(v["mult"])]
                     for k, v in (es.get("hand_levels") or {}).items()}
    rec["pile"] = pile_json(es)
    if screen == "shop" and es.get("shop"):
        sh = es["shop"]
        rec["shop"] = {"cards": [gen_item(c) for c in sh.get("cards") or []],
                       "vouchers": [gen_item(c) for c in sh.get("vouchers") or []],
                       "packs": [gen_item(c) for c in sh.get("packs") or []],
                       "reroll": num_or_int(es.get("reroll_cost", 0))}
    if screen == "pack" and es.get("pack"):
        p = es["pack"]
        rec["pack"] = {"name": wp.item_name(p["key"]), "kind": p["kind"], "left": int(p["choices_left"]),
                       "cards": [gen_item(dict(c, cost=None)) for c in p.get("cards") or []]}
    return rec


def drawn_after(pre_hand: list[dict], a: dict, post_hand: list[dict]) -> list[dict]:
    """Cards that appeared in the hand after a play / discard (multiset difference)."""
    gone = set(int(i) for i in a["cards"])
    kept = Counter(c["key"] for i, c in enumerate(pre_hand) if i not in gone and not c.get("hidden"))
    kept_fd = sum(1 for i, c in enumerate(pre_hand) if i not in gone and c.get("hidden"))
    new = []
    for c in post_hand:
        if c.get("hidden"):
            if kept_fd > 0:
                kept_fd -= 1
            else:
                new.append({"fd": 1})
            continue
        if kept[c["key"]] > 0:
            kept[c["key"]] -= 1
        else:
            new.append(card_json(c))
    return new


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def play_and_record(args) -> dict:
    torch.set_num_threads(max(1, min(3, args.threads)))
    deck_key = "b_" + args.deck.lower()
    stake_n = wp.STAKES.index(args.stake.upper()) + 1
    pol = load_policy(args.ckpt, torch.device("cpu"))
    pol.eval()
    extra = eval_env_extra("", pol) or {}
    cfg = {"stake": stake_n, "deck": args.deck.lower(), **extra, "unlock_mode": args.unlock}
    unlocked: list = []
    discovered: list = []
    if args.unlock == "full":
        full = be.BalatroEnv({**cfg, "unlock_mode": "full"})
        full.reset("PROFILE0")
        inf = full.info()
        unlocked = list(inf["unlock_keys"]) + list(inf.get("unlock_voucher_keys") or [])
        discovered = list(inf.get("discovered_tag_centers") or [])

    brain = wp.Brain(pol, cfg, args.seed, amp=not args.no_amp)
    ls = wp.Lockstep(args.seed, stake_n, deck_key, unlocked, discovered, bool(cfg.get("auto_order")))
    steps: list[dict] = []
    lines: list[str] = []
    n = 0
    t0 = time.time()
    try:
        while not brain.env.done and n < args.max_steps:
            es = ls.es
            obs = brain.env.obs()
            ip, a_win, fb = brain.choose()
            a_real = dict(brain.env.to_real_action(a_win))
            t = int(a_real["type"])
            rec = step_record(n + 1, es, obs, brain.last_value)
            words = safe_describe(a_real, es)
            move = {"words": words, "type": wp.ACTION_NAMES[t] if t < len(wp.ACTION_NAMES) else str(t),
                    "hl": highlights(a_real, es)}
            if fb:
                move["fallback"] = 1
            if t == wp.A_PLAY:
                move["reveal"] = [i for i in a_real["cards"] if es["hand"][i].get("hidden")]
            es_pre = es
            _gs, notes = wp.execute(a_real, es_pre, ls, False, lambda r: None)
            _o, _r, _term, _trunc, _mask, sinfo = brain.step(ip, a_win)
            n += 1
            lines.append(f"#{n} {wp.describe(a_real, es_pre)}")
            if notes:
                move["notes"] = notes
            res: dict = {}
            lp = sinfo.get("last_play")
            if lp:
                res["play"] = {"hand": lp["hand"], "chips": num_or_int(lp["chips"]),
                               "mult": num_or_int(lp["mult"]), "score": num_or_int(lp["score"]),
                               "total": num_or_int(sinfo["chips"]),
                               "req": num_or_int(sinfo.get("blind_chips") or 0)}
                if lp.get("dollars"):
                    res["play"]["dollars"] = num_or_int(lp["dollars"])
                if lp.get("debuffed"):
                    res["play"]["debuffed"] = True
            if t in (wp.A_PLAY, wp.A_DISCARD) and not brain.env.done:
                res["drawn"] = drawn_after(es_pre["hand"], a_real, ls.es.get("hand") or [])
            elif t in (wp.A_PLAY, wp.A_DISCARD):
                res["drawn"] = []
            if t == wp.A_CASH_OUT:
                res["money_after"] = num_or_int(sinfo["dollars"])
                res["money_before"] = num_or_int(es_pre["dollars"])
            if sinfo.get("blind_cleared"):
                res["blind_cleared"] = True
            rec["move"] = move
            rec["result"] = res
            steps.append(rec)
        info = brain.env.info()
        end_es = ls.es
        won = bool(info.get("won"))
        final = step_record(n + 1, end_es, brain.env.obs(), brain.last_value)
        final["final"] = True
        final["screen"] = "over"
        final.pop("hand", None)
        # The blind that ended the run: the last decision's blind.
        last_blind = next((s["blind"] for s in reversed(steps) if s.get("blind")), None)
        if last_blind and not won:
            final["blind"] = dict(last_blind)
            tot = next((s["result"]["play"]["total"] for s in reversed(steps)
                        if (s.get("result") or {}).get("play")), 0)
            final["blind"]["score"] = tot
        # a lost run is worth 0 from here; after a win the curve just carries its last value on
        final["value"] = steps[-1]["value"] if won else 0.0
        steps.append(final)
        if won:
            result = {"outcome": "won", "ante": int(steps[-2]["ante"]),
                      "text": f"Won: beat the ante-{steps[-2]['ante']} boss"}
        else:
            nm = (last_blind or {}).get("name", "?")
            ante = steps[-2]["ante"] if len(steps) > 1 else info.get("ante")
            result = {"outcome": "lost", "ante": int(ante), "blind": nm,
                      "text": f"Lost at ante {ante} to {nm}"}
        header = {
            "schema": SCHEMA, "seed": args.seed, "stake": args.stake.title(), "deck": args.deck.title(),
            "unlock": args.unlock, "net": Path(args.ckpt).name, "moves": n, "result": result,
            "fallbacks": brain.fallbacks, "seconds": round(time.time() - t0, 1),
        }
    finally:
        ls.close()
    return {"header": header, "steps": steps, "_lines": lines}


VIEWER = ROOT / "harness" / "viewer" / "run_inspector.html"
_PLACEHOLDER = '<script type="application/json" id="run"></script>'


def embed_html(run: dict, viewer: Path = VIEWER) -> str:
    """The viewer page with the run carried inside it (one file to share)."""
    tpl = viewer.read_text(encoding="utf-8")
    if _PLACEHOLDER not in tpl:
        raise SystemExit(f"{viewer} has no empty run block to fill")
    data = json.dumps(run, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    return tpl.replace(_PLACEHOLDER, '<script type="application/json" id="run">' + data + "</script>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--stake", default="GOLD", choices=wp.STAKES + [s.lower() for s in wp.STAKES])
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--unlock", default="full", choices=["full", "fresh"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--html", help="also write a one-file shareable page: the viewer with this run embedded")
    ap.add_argument("--moves-out", help="also write the plain move lines (for diffing with watch_play)")
    args = ap.parse_args()
    args.seed = args.seed.upper()
    args.stake = args.stake.upper()
    if not Path(args.ckpt).exists():
        print(f"checkpoint not found: {args.ckpt}", file=sys.stderr)
        return 2
    if not rc.REPLAY_CLI.exists():
        print(f"replay_cli not built: {rc.REPLAY_CLI}", file=sys.stderr)
        return 2
    run = play_and_record(args)
    lines = run.pop("_lines")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    if args.html:
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(embed_html(run), encoding="utf-8")
    if args.moves_out:
        Path(args.moves_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = run["header"]
    print(f"{h['seed']} {h['stake']} {h['deck']} unlock={h['unlock']}: {h['result']['text']}; "
          f"{h['moves']} moves, {out.stat().st_size / 1024:.0f} KB, {h['seconds']}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
