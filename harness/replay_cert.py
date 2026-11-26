"""Replay-parity certification: drive the SHIPPED game (balatrobot) and the
Rust engine (engine/examples/replay_cli.rs) in lockstep through complete runs
and diff the full state after every action.

Policy (v1, deterministic, computed from the REAL game's state only so both
sides always receive the identical action sequence):
  - blind select: always select (never skip)
  - in a blind: before the first play of the round, while discards remain and
    at most 4 discards used, discard the 3 lowest cards outside the best
    combo; then play the best combo (flush > quads > full house > trips >
    pair > high card; straights not searched) padded to 5 cards with the
    lowest leftovers. Pure function of the real hand's key list.
    (The naive "play 1-5" of tools/game_loop_parity loses every ante-1
    blind, which would leave shops/jokers untested.)
  - shop: buy the cheapest affordable JOKER while a slot is free (skipping
    engine-placeholder keys, a static list); then reroll once if $>=6; then
    buy the voucher if affordable; then leave
  - packs: never bought in v1 (pack open/pick flows are v2)
  - run ends at win (ante-8 boss beaten -> won flag) or game over

Usage:
  python harness/replay_cert.py [--seeds S1,S2,...] [--max-actions N] [--out DIR]

Prereqs: Steam running; balatrobot server up (script launches it if the
health endpoint doesn't answer); replay_cli built:
  cargo build --release --example replay_cli  (in engine/)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:12346"
REPLAY_CLI = ROOT / "engine" / "target" / "release" / "examples" / "replay_cli.exe"
LOGS = ROOT / "harness" / "cert_logs"

DEFAULT_SEEDS = [
    "TESTSEED", "AAAAAAAA", "7NPU2LVS", "ALEEB7HB", "IGOTNOTH",
    "OOOOO155", "BALATRO1", "QWERTYUI", "PARITY01", "CERTSEED",
]

# Jokers with no Rust implementation (engine/tests/fixtures/known_gaps_manifest.txt).
# The v1 buy policy skips them: buying one would let the real game apply an
# effect the engine can't mirror. Static list => policy stays deterministic
# and identical for both sides.
PLACEHOLDER_JOKERS = {
    "j_ceremonial", "j_loyalty_card", "j_todo_list", "j_luchador",
    "j_hanging_chad", "j_hit_the_road", "j_invisible", "j_drivers_license",
    "j_chicot", "j_perkeo",
}

# ---------------------------------------------------------------------------
# Real-game client (JSON-RPC 2.0 over HTTP POST)
# ---------------------------------------------------------------------------


def rpc(method: str, params: dict | None = None, timeout: float = 180.0):
    payload = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": 1}
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    if "error" in out:
        raise RuntimeError(f"{method}: {out['error']}")
    return out["result"]


def server_up() -> bool:
    try:
        rpc("health", timeout=5)
        return True
    except Exception:
        return False


def ensure_server():
    if server_up():
        return
    print("[cert] balatrobot server not up; launching...", flush=True)
    # CERT_GAMESPEED overrides --fast (10x): the shipped SMODS scoring
    # pipeline shows a speed-dependent race at 10x (see W3 in
    # CERT_REPORT.md), so v2 certification runs at a lower speed.
    speed = os.environ.get("CERT_GAMESPEED")
    speed_args = ["--gamespeed", speed] if speed else ["--fast"]
    subprocess.run(
        ["uvx", "balatrobot@1.5.2", "serve", *speed_args, "--no-audio",
         "--logs-path", str(ROOT / "harness" / "logs")],
        check=False)
    for _ in range(60):
        time.sleep(3)
        if server_up():
            print("[cert] server ready", flush=True)
            return
    raise RuntimeError("balatrobot server did not come up within 180s")


# ---------------------------------------------------------------------------
# Engine subprocess
# ---------------------------------------------------------------------------


class EngineProc:
    def __init__(self):
        self.p = subprocess.Popen(
            [str(REPLAY_CLI)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1)

    def call(self, obj: dict) -> dict:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("replay_cli died")
        d = json.loads(line)
        if not d.get("ok"):
            raise RuntimeError(f"engine refused {obj}: {d.get('error')}")
        return d

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        self.p.terminate()


# ---------------------------------------------------------------------------
# Profile unlocks (meta.jkr, deflate-compressed Lua "return {...}")
# ---------------------------------------------------------------------------


def _read_meta_section(section: str) -> list[str]:
    """Decode %AppData%/Balatro/<active profile>/meta.jkr -> keys=true of
    one section ("unlocked" / "discovered" / "alerted")."""
    appdata = Path(os.environ["APPDATA"]) / "Balatro"
    # settings.jkr carries the selected profile number.
    profile = 1
    st = appdata / "settings.jkr"
    if st.exists():
        raw = st.read_bytes()
        try:
            txt = zlib.decompress(raw, -15).decode("utf-8", "replace")
        except zlib.error:
            txt = raw.decode("utf-8", "replace")
        m = re.search(r'\["profile"\]\s*=\s*(\d+)', txt)
        if m:
            profile = int(m.group(1))
    meta = appdata / str(profile) / "meta.jkr"
    if not meta.exists():
        return []
    txt = zlib.decompress(meta.read_bytes(), -15).decode("utf-8", "replace")
    m = re.search(r'\["' + section + r'"\]=\{(.*?)\}', txt)
    if not m:
        return []
    return sorted(re.findall(r'\["([^"]+)"\]=true', m.group(1)))


def read_profile_unlocks() -> list[str]:
    return _read_meta_section("unlocked")


def read_profile_discovered() -> list[str]:
    """meta.jkr `discovered` section — the profile's discovered centers.
    Gates the Tag pool's `requires` entries (v2 finding: tag_rare/negative/
    foil/holo/polychrome are UNAVAILABLE on a fresh profile but available
    on this one)."""
    return _read_meta_section("discovered")


# ---------------------------------------------------------------------------
# Normalization
#
# Every transformation applied before diffing is listed here and in
# CERT_REPORT.md:
#  N1  real modifier.{enhancement,edition,seal} default to None when absent
#      (balatrobot omits the field for base cards); engine emits null.
#  N2  real "key" for playing cards is card_key ("H_A"); engine emits the
#      same via front_key. Shop playing cards likewise.
#  N3  blind status: engine "HIDE" -> "UPCOMING" (balatrobot's
#      convert_status_to_enum has no Hide branch and falls back to UPCOMING).
#  N4  numbers compared as floats with exact equality after float() cast
#      (real money/chips arrive as ints or floats; engine emits ints when
#      integral).
#  N5  deck order compared as the exact G.deck.cards array order both sides
#      (engine Deck mirrors emplace-front/draw-from-end semantics; verified
#      identical on TESTSEED without reversal).
#  N6  real hand level entries include example/played_this_round; only
#      level/chips/mult/played are compared.
#  N7  real shop voucher area is a list; engine models exactly one voucher
#      (Red deck, no Omen Globe ante-1 double). Compare [0] or absence.
#  N8  real won=None/absent treated as False.
#  N9  sell values compared for owned jokers/consumables (real cost.sell).
#  N10 chips (round score) taken from real round.chips.
#  N11 (in norm_real) enhancement only compared for playing-card sets.
#  N12 the run's FIRST shop pack slot is `p_buffoon_normal_..math.random(1,2)`
#      (get_pack, common_events.lua:2223-2227) — the GLOBAL math.random
#      stream, whose state depends on UI-side consumption in the shipped
#      game. The variant is not seed-derivable (art-only difference), so
#      both variants normalize to "p_buffoon_normal_*".
#  N13 (v2) open-pack state: balatrobot reports the SMODS state name
#      SMODS_BOOSTER_OPENED for every pack kind; the engine reports
#      TAROT_PACK/PLANET_PACK/SPECTRAL_PACK/STANDARD_PACK/BUFFOON_PACK.
#      Both normalize to "PACK_OPEN" (the pack KIND is still fully
#      compared through the pack card list, N15).
#  N14 (v2) blind skip-tags: real blinds.small/big.tag_name (display name
#      from G.GAME.round_resets.blind_tags) vs engine blinds tag field
#      (TagProto name for tag_small/tag_big). "" on the real side -> None.
#      The boss row has no tag on either side.
#  N15 (v2) while a pack is open the real shop areas are hidden from the
#      normalized view (balatrobot keeps exposing G.shop_jokers, the
#      engine keeps its ShopState); both sides compare shop only in SHOP
#      state, and instead compare the open pack's card list
#      (key/enhancement/edition/seal, in table order) every action.
# ---------------------------------------------------------------------------

ENGINE_PACK_STATES = {
    "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK", "STANDARD_PACK",
    "BUFFOON_PACK",
}


def norm_pack_key(key):
    if isinstance(key, str) and key.startswith("p_buffoon_normal_"):
        return "p_buffoon_normal_*"  # N12
    return key


def mod_of(card: dict) -> dict:
    m = card.get("modifier") or {}
    if isinstance(m, list):  # empty Lua table serializes as []
        m = {}
    return m


def norm_real_hand_card(c: dict) -> dict:
    m = mod_of(c)
    st = c.get("state") or {}
    if isinstance(st, list):
        st = {}
    return {
        "key": c.get("key"),
        "enhancement": m.get("enhancement"),
        "edition": m.get("edition"),
        "seal": m.get("seal"),
        "debuff": bool(st.get("debuff")),
        "hidden": bool(st.get("hidden")),
    }


def norm_engine_hand_card(c: dict) -> dict:
    return {
        "key": c["key"],
        "enhancement": c["enhancement"],
        "edition": c["edition"],
        "seal": c["seal"],
        "debuff": bool(c["debuff"]),
        "hidden": bool(c["hidden"]),
    }


def norm_real(gs: dict) -> dict:
    """Project the balatrobot gamestate onto the comparable schema."""
    rnd = gs.get("round") or {}
    hand_area = gs.get("hand") or {}
    deck_area = gs.get("cards") or {}
    jokers_area = gs.get("jokers") or {}
    cons_area = gs.get("consumables") or {}
    blinds = gs.get("blinds") or {}

    state = gs.get("state")
    if state == "SMODS_BOOSTER_OPENED":  # N13
        state = "PACK_OPEN"

    d = {
        "state": state,
        "dollars": float(gs.get("money", 0)),
        "chips": float(rnd.get("chips", 0)),
        "hands_left": rnd.get("hands_left", 0),
        "discards_left": rnd.get("discards_left", 0),
        "ante": gs.get("ante_num"),
        "round": gs.get("round_num"),
        "won": bool(gs.get("won")),
        "reroll_cost": float(rnd.get("reroll_cost", 0)),
        "deck_count": len(deck_area.get("cards") or []),
        "deck": [c.get("key") for c in (deck_area.get("cards") or [])],
        "hand": [norm_real_hand_card(c) for c in (hand_area.get("cards") or [])],
        "jokers": [
            {"key": c.get("key"), "edition": mod_of(c).get("edition"),
             "sell": float((c.get("cost") or {}).get("sell", 0))}
            for c in (jokers_area.get("cards") or [])
        ],
        "consumables": [
            {"key": c.get("key"),
             "sell": float((c.get("cost") or {}).get("sell", 0))}
            for c in (cons_area.get("cards") or [])
        ],
        "blinds": {
            k: {"name": v.get("name"), "score": v.get("score"),
                "status": v.get("status"),
                # N14: skip-tag display name for small/big; boss has none.
                "tag": (v.get("tag_name") or None) if k != "boss" else None}
            for k, v in blinds.items()
        },
        "hand_levels": {
            name: {"level": h.get("level"), "chips": float(h.get("chips", 0)),
                   "mult": float(h.get("mult", 0)), "played": h.get("played", 0)}
            for name, h in (gs.get("hands") or {}).items()
        },
    }

    # Shop areas exist only in SHOP state (and linger otherwise; only
    # compared while the engine also reports a shop).
    shop_cards = (gs.get("shop") or {}).get("cards")
    voucher_cards = (gs.get("vouchers") or {}).get("cards")
    pack_cards = (gs.get("packs") or {}).get("cards")
    if gs.get("state") == "SHOP":
        d["shop"] = {
            "cards": [
                # N11: balatrobot fills modifier.enhancement from
                # ability.effect for EVERY card set, so shop jokers carry
                # their effect string ("SOCIALIZED MULT", "", ...). Only
                # playing cards (DEFAULT/ENHANCED sets) carry a real
                # enhancement; other sets normalize to None ('' too).
                {"key": c.get("key"),
                 "enhancement": (mod_of(c).get("enhancement") or None)
                 if c.get("set") in ("DEFAULT", "ENHANCED") else None,
                 "edition": mod_of(c).get("edition"),
                 "cost": float((c.get("cost") or {}).get("buy", 0))}
                for c in (shop_cards or [])
            ],
            "voucher": (
                {"key": voucher_cards[0].get("key"),
                 "cost": float((voucher_cards[0].get("cost") or {}).get("buy", 0))}
                if voucher_cards else None
            ),
            "packs": [
                {"key": norm_pack_key(c.get("key")),
                 "cost": float((c.get("cost") or {}).get("buy", 0))}
                for c in (pack_cards or [])
            ],
        }
    else:
        d["shop"] = None

    # N15: the open pack's contents (real `pack` area = G.pack_cards).
    open_pack = (gs.get("pack") or {}).get("cards")
    if state == "PACK_OPEN":
        d["pack"] = [
            {"key": c.get("key"),
             "enhancement": (mod_of(c).get("enhancement") or None)
             if c.get("set") in ("DEFAULT", "ENHANCED") else None,  # N11
             "edition": mod_of(c).get("edition"),
             "seal": mod_of(c).get("seal")}
            for c in (open_pack or [])
        ]
    else:
        d["pack"] = None
    return d


def norm_engine(es: dict) -> dict:
    blinds = {}
    for k, v in es["blinds"].items():
        status = v["status"]
        if status == "HIDE":  # N3
            status = "UPCOMING"
        blinds[k] = {"name": v["name"], "score": v["score"], "status": status,
                     "tag": v.get("tag") if k != "boss" else None}  # N14
    state = es["state"]
    if state in ENGINE_PACK_STATES:  # N13
        state = "PACK_OPEN"
    d = {
        "state": state,
        "dollars": float(es["dollars"]),
        "chips": float(es["chips"]),
        "hands_left": es["hands_left"],
        "discards_left": es["discards_left"],
        "ante": es["ante"],
        "round": es["round"],
        "won": bool(es["won"]),
        "reroll_cost": float(es["reroll_cost"]),
        "deck_count": es["deck_count"],
        "deck": es["deck"],
        "hand": [norm_engine_hand_card(c) for c in es["hand"]],
        "jokers": [
            {"key": j["key"], "edition": j["edition"], "sell": float(j["sell"])}
            for j in es["jokers"]
        ],
        "consumables": [
            {"key": c["key"], "sell": float(c["sell"])} for c in es["consumables"]
        ],
        "blinds": blinds,
        "hand_levels": {
            name: {"level": h["level"], "chips": float(h["chips"]),
                   "mult": float(h["mult"]), "played": h["played"]}
            for name, h in es["hand_levels"].items()
        },
    }
    if es["shop"] is not None and es["state"] == "SHOP":  # N15
        d["shop"] = {
            "cards": [
                {"key": c["key"], "enhancement": c["enhancement"],
                 "edition": c["edition"], "cost": float(c["cost"])}
                for c in es["shop"]["cards"]
            ],
            "voucher": (
                {"key": es["shop"]["voucher"]["key"],
                 "cost": float(es["shop"]["voucher"]["cost"])}
                if es["shop"]["voucher"] else None
            ),
            "packs": [
                {"key": norm_pack_key(c["key"]), "cost": float(c["cost"])}
                for c in es["shop"]["packs"]
            ],
        }
    else:
        d["shop"] = None

    # N15: open pack contents.
    if es.get("pack") is not None and d["state"] == "PACK_OPEN":
        d["pack"] = [
            {"key": c["key"], "enhancement": c.get("enhancement"),
             "edition": c.get("edition"), "seal": c.get("seal")}
            for c in es["pack"]["cards"]
        ]
    else:
        d["pack"] = None
    return d


def diff_states(real: dict, eng: dict) -> list[str]:
    """Field-by-field diff of the two normalized states."""
    out: list[str] = []

    def walk(path: str, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                walk(f"{path}.{k}", a.get(k), b.get(k))
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out.append(f"{path}: length real={len(a)} engine={len(b)} "
                           f"(real={a!r:.300} engine={b!r:.300})")
                return
            for i, (x, y) in enumerate(zip(a, b)):
                walk(f"{path}[{i}]", x, y)
        else:
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if float(a) != float(b):
                    out.append(f"{path}: real={a} engine={b}")
            elif a != b:
                out.append(f"{path}: real={a!r} engine={b!r}")

    walk("", real, eng)
    return out


# ---------------------------------------------------------------------------
# Deterministic v1 policy (reads the REAL game's normalized state only)
# ---------------------------------------------------------------------------

RANK_VAL = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
            "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}


def best_combo(keys: list[str]) -> list[int]:
    """Indices (into the sorted hand) of the best simple combo:
    flush > quads > full house > trips > pair > highest card.
    Deterministic; straights are not searched."""
    suits = [k.split("_")[0] for k in keys]
    vals = [RANK_VAL.get(k.split("_")[1], 0) for k in keys]
    n = len(keys)
    # Flush: hand is sorted by nominal desc, so the first 5 of a suit are
    # its highest.
    for s in ("S", "H", "D", "C"):
        idx = [i for i in range(n) if suits[i] == s]
        if len(idx) >= 5:
            return idx[:5]
    groups: dict[int, list[int]] = {}
    for i, v in enumerate(vals):
        groups.setdefault(v, []).append(i)
    ordered = sorted(groups.values(), key=lambda g: (len(g), vals[g[0]]),
                     reverse=True)
    best = ordered[0]
    if len(best) >= 4:
        return sorted(best[:4])
    if len(best) == 3 and len(ordered) > 1 and len(ordered[1]) >= 2:
        return sorted(best + ordered[1][:2])  # full house
    return sorted(best[: min(len(best), 5)])


def choose_play(keys: list[str]) -> list[int]:
    """Best combo padded to 5 with the lowest leftover cards (padding never
    changes the scored hand for pair-type combos; always playing 5 keeps
    'must play 5 cards' bosses satisfiable)."""
    combo = best_combo(keys)
    pad = [i for i in range(len(keys) - 1, -1, -1) if i not in combo]
    out = list(combo)
    while len(out) < 5 and pad:
        out.append(pad.pop(0))
    return sorted(out)


def choose_discard(keys: list[str]) -> list[int]:
    """Up to 3 lowest-value cards outside the best combo."""
    combo = set(best_combo(keys))
    vals = [RANK_VAL.get(k.split("_")[1], 0) for k in keys]
    non = sorted((i for i in range(len(keys)) if i not in combo),
                 key=lambda i: (vals[i], -i))
    return sorted(non[:3])


def decide(real_raw: dict, shop_rerolled: bool) -> tuple[str, dict] | None:
    """Return (action, params) or None to stop the run."""
    state = real_raw.get("state")
    if state == "BLIND_SELECT":
        return ("select", {})
    if state == "SELECTING_HAND":
        rnd = real_raw.get("round") or {}
        keys = [c.get("key") for c in ((real_raw.get("hand") or {}).get("cards") or [])]
        if (rnd.get("hands_played", 0) == 0 and rnd.get("discards_left", 0) > 0
                and rnd.get("discards_used", 0) < 4 and len(keys) >= 5):
            d = choose_discard(keys)
            if d:
                return ("discard", {"cards": d})
        return ("play", {"cards": choose_play(keys)})
    if state == "ROUND_EVAL":
        return ("cash_out", {})
    if state == "SHOP":
        money = float(real_raw.get("money", 0))
        jok = real_raw.get("jokers") or {}
        slots_free = jok.get("count", 0) < jok.get("limit", 5)
        shop_cards = ((real_raw.get("shop") or {}).get("cards")) or []
        if slots_free:
            best = None
            for i, c in enumerate(shop_cards):
                if c.get("set") != "JOKER":
                    continue
                if c.get("key") in PLACEHOLDER_JOKERS:
                    continue
                cost = float((c.get("cost") or {}).get("buy", 0))
                if cost <= money and (best is None or cost < best[1]):
                    best = (i, cost)
            if best is not None:
                return ("buy_card", {"card": best[0]})
        if not shop_rerolled and money >= 6:
            return ("reroll", {})
        vouchers = ((real_raw.get("vouchers") or {}).get("cards")) or []
        if vouchers:
            vcost = float((vouchers[0].get("cost") or {}).get("buy", 0))
            if vcost <= money:
                return ("buy_voucher", {"voucher": 0})
        return ("next_round", {})
    return None  # GAME_OVER / won / unknown


# Map policy actions -> (real RPC call, engine command builder)
def real_call(action: str, params: dict):
    if action == "select":
        return rpc("select")
    if action == "skip":
        return rpc("skip")
    if action == "discard":
        return rpc("discard", {"cards": params["cards"]})
    if action == "play":
        return rpc("play", {"cards": params["cards"]})
    if action == "cash_out":
        return rpc("cash_out")
    if action in ("buy_card", "buy_cons", "buy_pcard"):
        return rpc("buy", {"card": params["card"]})
    if action == "buy_voucher":
        return rpc("buy", {"voucher": params["voucher"]})
    if action == "buy_pack":
        return rpc("buy", {"pack": params["pack"]})
    if action == "pack_pick":
        p = {"card": params["card"]}
        if params.get("targets"):
            p["targets"] = params["targets"]
        return rpc("pack", p)
    if action == "pack_skip":
        return rpc("pack", {"skip": True})
    if action == "use":
        p = {"consumable": params["consumable"]}
        if params.get("targets"):
            p["cards"] = params["targets"]
        return rpc("use", p)
    if action == "sell_joker":
        return rpc("sell", {"joker": params["joker"]})
    if action == "sell_cons":
        return rpc("sell", {"consumable": params["consumable"]})
    if action == "rearrange_jokers":
        return rpc("rearrange", {"jokers": params["order"]})
    if action == "set":
        return rpc("set", params)
    if action == "add":
        return rpc("add", {"key": params["key"]})
    if action == "reroll":
        return rpc("reroll")
    if action == "next_round":
        return rpc("next_round")
    raise ValueError(action)


def engine_cmd(action: str, params: dict) -> dict:
    if action == "select":
        return {"cmd": "select_blind"}
    if action == "skip":
        return {"cmd": "skip_blind"}
    if action == "discard":
        return {"cmd": "discard", "positions": params["cards"]}
    if action == "play":
        return {"cmd": "play", "positions": params["cards"]}
    if action == "cash_out":
        return {"cmd": "cash_out"}
    if action == "buy_card":
        return {"cmd": "buy_joker", "index": params["card"]}
    if action == "buy_cons":
        return {"cmd": "buy_consumable", "index": params["card"]}
    if action == "buy_pcard":
        return {"cmd": "buy_playing_card", "index": params["card"]}
    if action == "buy_voucher":
        return {"cmd": "buy_voucher"}
    if action == "buy_pack":
        return {"cmd": "buy_pack", "index": params["pack"]}
    if action == "pack_pick":
        return {"cmd": "pack_pick", "index": params["card"],
                "targets": params.get("targets") or []}
    if action == "pack_skip":
        return {"cmd": "pack_skip"}
    if action == "use":
        return {"cmd": "use_consumable", "index": params["consumable"],
                "targets": params.get("targets") or []}
    if action == "sell_joker":
        return {"cmd": "sell_joker", "index": params["joker"]}
    if action == "sell_cons":
        return {"cmd": "sell_consumable", "index": params["consumable"]}
    if action == "rearrange_jokers":
        return {"cmd": "rearrange_jokers", "order": params["order"]}
    if action == "set":
        return {"cmd": "set", **params}
    if action == "add":
        key = params["key"]
        if key.startswith("j_"):
            return {"cmd": "add_joker", "key": key}
        return {"cmd": "add_consumable", "key": key}
    if action == "reroll":
        return {"cmd": "reroll"}
    if action == "next_round":
        return {"cmd": "end_shop"}
    raise ValueError(action)


# ---------------------------------------------------------------------------
# Engine-only dry run (policy tuning / plumbing check; no real game needed)
# ---------------------------------------------------------------------------


def engine_as_real(es: dict) -> dict:
    """Adapt an engine dump to the balatrobot shape decide() reads."""
    shop = es.get("shop")
    return {
        "state": es["state"],
        "money": es["dollars"],
        "won": es["won"],
        "ante_num": es["ante"],
        "round": {
            "hands_played": es["hands_played"],
            "discards_left": es["discards_left"],
            "discards_used": es["discards_used"],
            "hands_left": es["hands_left"],
            "chips": es["chips"],
        },
        "hand": {"count": len(es["hand"]),
                 "cards": [{"key": c["key"]} for c in es["hand"]]},
        "jokers": {"count": es["joker_count"], "limit": es["joker_slots"]},
        "shop": ({"cards": [
            {"key": c["center"],
             "set": "JOKER" if c["center"].startswith("j_") else "OTHER",
             "cost": {"buy": c["cost"]}}
            for c in shop["cards"]]} if shop else None),
        "vouchers": {"cards": ([{"key": shop["voucher"]["key"],
                                 "cost": {"buy": shop["voucher"]["cost"]}}]
                               if shop and shop["voucher"] else [])},
    }


def dry_run_seed(seed: str, unlocked: list[str], max_actions: int) -> dict:
    eng = EngineProc()
    try:
        es = eng.call({"cmd": "new_run", "seed": seed, "unlocked": unlocked,
                        "discovered": read_profile_discovered()})
        shop_rerolled = False
        n = 0
        max_ante = 1
        buys = 0
        while n < max_actions:
            pseudo = engine_as_real(es)
            max_ante = max(max_ante, es["ante"])
            if pseudo["won"]:
                return {"seed": seed, "outcome": "won", "actions": n,
                        "ante": max_ante, "buys": buys}
            if pseudo["state"] == "GAME_OVER":
                return {"seed": seed, "outcome": "game_over", "actions": n,
                        "ante": max_ante, "buys": buys}
            act = decide(pseudo, shop_rerolled)
            if act is None:
                return {"seed": seed, "outcome": f"stop_{pseudo['state']}",
                        "actions": n, "ante": max_ante, "buys": buys}
            action, params = act
            if action == "reroll":
                shop_rerolled = True
            if action == "cash_out":
                shop_rerolled = False
            if action == "buy_card":
                buys += 1
            es = eng.call(engine_cmd(action, params))
            n += 1
        return {"seed": seed, "outcome": "max_actions", "actions": n,
                "ante": max_ante, "buys": buys}
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# One certified run
# ---------------------------------------------------------------------------


def run_seed(seed: str, unlocked: list[str], max_actions: int,
             log_path: Path, stop_on_mismatch: int = 12) -> dict:
    eng = EngineProc()
    log = log_path.open("w", encoding="utf-8")
    result = {"seed": seed, "actions": 0, "mismatch_actions": 0,
              "mismatches": [], "outcome": "?", "started": time.time()}

    def emit(rec: dict):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    try:
        # Reset the real game to MENU, then start both runs.
        gs = rpc("gamestate")
        if gs.get("state") != "MENU":
            rpc("menu")
        rpc("start", {"deck": "RED", "stake": "WHITE", "seed": seed})
        real_raw = rpc("gamestate")
        eng_raw = eng.call({"cmd": "new_run", "seed": seed, "unlocked": unlocked,
                        "discovered": read_profile_discovered()})

        shop_rerolled = False
        action_label = "start"
        n = 0
        while True:
            # ---- compare ----
            nr, ne = norm_real(real_raw), norm_engine(eng_raw)
            mismatches = diff_states(nr, ne)
            emit({"n": n, "action": action_label,
                  "real_state": real_raw.get("state"),
                  "mismatches": mismatches,
                  "real": nr, "engine": ne})
            if mismatches:
                result["mismatch_actions"] += 1
                result["mismatches"].append(
                    {"n": n, "action": action_label, "diffs": mismatches})
                print(f"[{seed}] MISMATCH at #{n} {action_label}: "
                      f"{mismatches[:4]}", flush=True)
                if result["mismatch_actions"] >= stop_on_mismatch:
                    result["outcome"] = "aborted_mismatch"
                    break

            # ---- stop conditions ----
            if real_raw.get("won"):
                result["outcome"] = "won"
                break
            if real_raw.get("state") == "GAME_OVER":
                result["outcome"] = "game_over"
                break
            if n >= max_actions:
                result["outcome"] = "max_actions"
                break
            if time.time() - result["started"] > 2100:  # 35 min budget/seed
                result["outcome"] = "time_budget"
                break

            # ---- next action ----
            if real_raw.get("state") == "SHOP" and action_label in (
                    "select", "cash_out", "start"):
                shop_rerolled = False  # entered a fresh shop
            if action_label == "cash_out":
                shop_rerolled = False
            act = decide(real_raw, shop_rerolled)
            if act is None:
                result["outcome"] = f"stopped_{real_raw.get('state')}"
                break
            action, params = act
            if action == "reroll":
                shop_rerolled = True
            if action == "select":
                shop_rerolled = False

            action_label = f"{action}:{params}" if params else action
            try:
                # W1: balatrobot v1.5.2 cash_out race — G.FUNCS.cash_out reads
                # G.GAME.current_round.dollars, which the round-eval 'bottom'
                # row event only assigns ~0.5-1s (in-game) after ROUND_EVAL
                # is entered. Calling cash_out immediately pays the PREVIOUS
                # round's total. Wait for the event queue to settle first
                # (2.5s real = 25s in-game at --fast).
                if action == "cash_out":
                    time.sleep(2.5)
                real_call(action, params)
                real_raw = rpc("gamestate")
            except Exception as e:
                result["outcome"] = f"real_error:{e}"
                emit({"n": n + 1, "action": action_label, "error": str(e)})
                break
            try:
                eng_raw = eng.call(engine_cmd(action, params))
            except Exception as e:
                result["outcome"] = f"engine_error:{e}"
                emit({"n": n + 1, "action": action_label, "engine_error": str(e)})
                break
            n += 1
            result["actions"] = n
    finally:
        result["elapsed_s"] = round(time.time() - result["started"], 1)
        emit({"summary": {k: v for k, v in result.items() if k != "mismatches"},
              "mismatch_count": len(result["mismatches"])})
        log.close()
        eng.close()
    return result


# ---------------------------------------------------------------------------
# v2: policy view (one schema fed from EITHER side)
#
# The live policy is a pure function of the REAL game's reported state: the
# view below is built from the balatrobot gamestate during certification.
# The same view can be built from an engine dump for engine-only dry runs
# (policy tuning / seed hunting) — the two builders emit the identical
# schema, so a certified-equal state yields the identical action.
# ---------------------------------------------------------------------------

PLANET_KEYS = {
    "c_mercury": "Pair", "c_venus": "Three of a Kind", "c_earth": "Full House",
    "c_mars": "Four of a Kind", "c_jupiter": "Flush", "c_saturn": "Straight",
    "c_uranus": "Two Pair", "c_neptune": "Straight Flush",
    "c_pluto": "High Card", "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House", "c_eris": "Flush Five",
}
SPECTRAL_KEYS = {
    "c_familiar", "c_grim", "c_incantation", "c_talisman", "c_aura",
    "c_wraith", "c_sigil", "c_ouija", "c_ectoplasm", "c_immolate",
    "c_ankh", "c_deja_vu", "c_hex", "c_trance", "c_medium", "c_cryptid",
    "c_soul", "c_black_hole",
}


def key_set(center_key: str) -> str:
    """Balatrobot-style SET for an engine center key."""
    if center_key.startswith("j_"):
        return "JOKER"
    if center_key in PLANET_KEYS or center_key == "c_black_hole":
        return "PLANET"
    if center_key in SPECTRAL_KEYS:
        return "SPECTRAL"
    if center_key.startswith("c_"):
        return "TAROT"
    if center_key.startswith("p_"):
        return "BOOSTER"
    if center_key.startswith("v_"):
        return "VOUCHER"
    return "DEFAULT"


def view_from_real(gs: dict) -> dict:
    state = gs.get("state")
    if state == "SMODS_BOOSTER_OPENED":
        state = "PACK_OPEN"
    rnd = gs.get("round") or {}
    blinds = gs.get("blinds") or {}
    jok = gs.get("jokers") or {}
    cons = gs.get("consumables") or {}
    on_deck = None
    for k in ("small", "big", "boss"):
        if (blinds.get(k) or {}).get("status") == "SELECT":
            on_deck = k
    cur = None
    for k in ("boss", "big", "small"):
        if (blinds.get(k) or {}).get("status") == "CURRENT":
            cur = blinds[k]
    return {
        "state": state,
        "money": float(gs.get("money", 0)),
        "won": bool(gs.get("won")),
        "ante": gs.get("ante_num", 1),
        "chips": float(rnd.get("chips", 0)),
        "hands_left": rnd.get("hands_left", 0),
        "discards_left": rnd.get("discards_left", 0),
        "blind_score": float((cur or {}).get("score", 0)),
        "blind_name": (cur or {}).get("name"),
        "on_deck": on_deck,
        "on_deck_tag": (blinds.get(on_deck) or {}).get("tag_name") if on_deck else None,
        "hand": [
            {"key": c.get("key"), "enh": mod_of(c).get("enhancement"),
             "hidden": bool((c.get("state") or {}).get("hidden")
                            if not isinstance(c.get("state"), list) else False)}
            for c in ((gs.get("hand") or {}).get("cards") or [])
        ],
        "joker_count": jok.get("count", 0),
        "joker_limit": jok.get("limit", 5),
        "joker_keys": [c.get("key") for c in (jok.get("cards") or [])],
        "joker_editions": [mod_of(c).get("edition") for c in (jok.get("cards") or [])],
        "cons": [
            {"key": c.get("key"), "set": c.get("set")}
            for c in (cons.get("cards") or [])
        ],
        "cons_limit": cons.get("limit", 2),
        "shop_cards": [
            {"key": c.get("key"), "set": c.get("set"),
             "cost": float((c.get("cost") or {}).get("buy", 0))}
            for c in (((gs.get("shop") or {}).get("cards")) or [])
        ],
        "voucher": (
            {"key": v[0].get("key"),
             "cost": float((v[0].get("cost") or {}).get("buy", 0))}
            if (v := ((gs.get("vouchers") or {}).get("cards"))) else None
        ),
        "packs": [
            {"key": c.get("key"), "cost": float((c.get("cost") or {}).get("buy", 0))}
            for c in (((gs.get("packs") or {}).get("cards")) or [])
        ],
        "pack": (
            [{"key": c.get("key"), "set": c.get("set")}
             for c in ((gs.get("pack") or {}).get("cards") or [])]
            if state == "PACK_OPEN" else None
        ),
        "levels": {
            name: {"chips": float(h.get("chips", 0)),
                   "mult": float(h.get("mult", 0)),
                   "played": h.get("played", 0)}
            for name, h in (gs.get("hands") or {}).items()
        },
    }


def view_from_engine(es: dict) -> dict:
    state = es["state"]
    if state in ENGINE_PACK_STATES:
        state = "PACK_OPEN"
    blinds = es["blinds"]
    on_deck = None
    for k in ("small", "big", "boss"):
        if blinds[k]["status"] == "SELECT":
            on_deck = k
    cur = None
    for k in ("boss", "big", "small"):
        if blinds[k]["status"] == "CURRENT":
            cur = blinds[k]
    shop = es.get("shop") if es["state"] == "SHOP" else None
    return {
        "state": state,
        "money": float(es["dollars"]),
        "won": bool(es["won"]),
        "ante": es["ante"],
        "chips": float(es["chips"]),
        "hands_left": es["hands_left"],
        "discards_left": es["discards_left"],
        "blind_score": float((cur or {}).get("score", 0)),
        "blind_name": (cur or {}).get("name"),
        "on_deck": on_deck,
        "on_deck_tag": blinds[on_deck].get("tag") if on_deck else None,
        "hand": [{"key": c["key"], "enh": c["enhancement"],
                  "hidden": bool(c["hidden"])} for c in es["hand"]],
        "joker_count": es["joker_count"],
        "joker_limit": es["joker_slots"],
        "joker_keys": [j["key"] for j in es["jokers"]],
        "joker_editions": [j["edition"] for j in es["jokers"]],
        "cons": [{"key": c["key"], "set": key_set(c["key"])}
                 for c in es["consumables"]],
        "cons_limit": es["consumable_slots"],
        "shop_cards": [
            {"key": c["key"], "set": key_set(c["center"]), "cost": float(c["cost"])}
            for c in (shop["cards"] if shop else [])
        ],
        "voucher": (
            {"key": shop["voucher"]["key"], "cost": float(shop["voucher"]["cost"])}
            if shop and shop["voucher"] else None
        ),
        "packs": [
            {"key": c["key"], "cost": float(c["cost"])}
            for c in (shop["packs"] if shop else [])
        ],
        "pack": (
            [{"key": c["key"], "set": key_set(c["center"])}
             for c in es["pack"]["cards"]]
            if es.get("pack") is not None and state == "PACK_OPEN" else None
        ),
        "levels": {
            name: {"chips": float(h["chips"]), "mult": float(h["mult"]),
                   "played": h["played"]}
            for name, h in es["hand_levels"].items()
        },
    }


# ---------------------------------------------------------------------------
# v2: static play estimator (straights included; joker effects ignored — a
# deterministic function of the reported hand + hand levels only)
# ---------------------------------------------------------------------------

CHIP_VAL = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
            "T": 10, "J": 10, "Q": 10, "K": 10, "A": 11}


def eval_subset(cards: list[dict], levels: dict) -> tuple[str, float]:
    """(hand type name, chips*mult estimate) for playing exactly `cards`.
    Stones always score; Wilds count as every suit; Bonus/Mult enhancements
    included; everything else (editions, seals, jokers, boss debuffs)
    ignored — close enough to steer, exact play still scored by the game."""
    stones = [c for c in cards if c["enh"] == "STONE"]
    normal = [c for c in cards if c["enh"] != "STONE"]
    ranks, suits = [], []
    for c in normal:
        parts = (c["key"] or "?_?").split("_")
        suits.append(parts[0])
        ranks.append(parts[1] if len(parts) > 1 else "?")
    vals = [RANK_VAL.get(r, 0) for r in ranks]
    n = len(normal)
    groups: dict[int, list[int]] = {}
    for i, v in enumerate(vals):
        groups.setdefault(v, []).append(i)
    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    is_flush = (
        len(cards) == 5 and n >= 1
        and len({s for s, c in zip(suits, normal) if c["enh"] != "WILD"}) <= 1
    )
    distinct = sorted(set(vals))
    is_straight = False
    if len(cards) == 5 and n == 5 and len(distinct) == 5:
        if distinct[-1] - distinct[0] == 4:
            is_straight = True
        elif distinct == [2, 3, 4, 5, 14]:  # wheel
            is_straight = True
    scoring: list[int] = []
    if sizes and sizes[0] == 5:
        name = "Flush Five" if is_flush else "Five of a Kind"
        scoring = list(range(n))
    elif is_flush and sizes[:2] == [3, 2]:
        name, scoring = "Flush House", list(range(n))
    elif is_straight and is_flush:
        name, scoring = "Straight Flush", list(range(n))
    elif sizes and sizes[0] == 4:
        name = "Four of a Kind"
        scoring = next(g for g in groups.values() if len(g) == 4)
    elif sizes[:2] == [3, 2]:
        name, scoring = "Full House", list(range(n))
    elif is_flush:
        name, scoring = "Flush", list(range(n))
    elif is_straight:
        name, scoring = "Straight", list(range(n))
    elif sizes and sizes[0] == 3:
        name = "Three of a Kind"
        scoring = next(g for g in groups.values() if len(g) == 3)
    elif sizes[:2] == [2, 2]:
        name = "Two Pair"
        scoring = [i for g in groups.values() if len(g) == 2 for i in g]
    elif sizes and sizes[0] == 2:
        name = "Pair"
        scoring = next(g for g in groups.values() if len(g) == 2)
    else:
        name = "High Card"
        scoring = [max(range(n), key=lambda i: vals[i])] if n else []
    lv = levels.get(name) or {"chips": 5.0, "mult": 1.0}
    chips = lv["chips"] + 50.0 * len(stones)
    mult = lv["mult"]
    for i in scoring:
        chips += CHIP_VAL.get(ranks[i], 0)
        if normal[i]["enh"] == "BONUS":
            chips += 30
        elif normal[i]["enh"] == "MULT":
            mult += 4
    return name, chips * mult


def best_play_v2(view: dict, banned_types: set[str],
                 only_type: str | None) -> tuple[list[int], str, float]:
    """Best 5-card subset (all of a smaller hand) by the static estimate,
    honoring The Eye (banned types) and The Mouth (single type)."""
    hand = view["hand"]
    n = len(hand)
    k = min(5, n)
    from itertools import combinations
    # W3 mitigation: never include face-down cards in a play when at least
    # k face-up cards exist (the shipped SMODS beta can drop the mult on
    # plays containing face-down cards; engine scores them correctly, so
    # such plays would diverge).
    avail = [i for i in range(n) if not hand[i].get("hidden")]
    if len(avail) < k:
        avail = list(range(n))
    best = None
    for combo in combinations(avail, k):
        cards = [hand[i] for i in combo]
        name, est = eval_subset(cards, view["levels"])
        if name in banned_types:
            continue
        if only_type is not None and name != only_type:
            continue
        if best is None or est > best[2]:
            best = (list(combo), name, est)
    return best  # None when the type restriction can't be satisfied


# ---------------------------------------------------------------------------
# v2: policy (phase0 decision rules ported; see engine/examples/phase0.rs)
# ---------------------------------------------------------------------------

def joker_tier(key: str, ante: int) -> int:
    """Verbatim port of phase0.rs joker_tier."""
    if key in ("j_madness", "j_ceremonial", "j_burglar", "j_stuntman",
               "j_troubadour"):
        return 0
    if key in ("j_blueprint", "j_brainstorm", "j_triboulet", "j_caino",
               "j_yorick", "j_perkeo", "j_chicot", "j_duo", "j_trio",
               "j_family", "j_order", "j_tribe", "j_baron", "j_ancient",
               "j_idol", "j_steel_joker", "j_glass", "j_hologram",
               "j_constellation", "j_campfire", "j_acrobat", "j_photograph",
               "j_lucky_cat", "j_flower_pot", "j_seeing_double",
               "j_drivers_license", "j_bloodstone", "j_baseball",
               "j_cavendish", "j_card_sharp", "j_obelisk", "j_vampire",
               "j_throwback", "j_hit_the_road", "j_stencil"):
        return 5
    if key in ("j_ride_the_bus", "j_green_joker", "j_red_card", "j_supernova",
               "j_abstract", "j_fortune_teller", "j_flash", "j_trousers",
               "j_castle", "j_wee", "j_runner", "j_square", "j_bull",
               "j_dusk", "j_hack", "j_mime", "j_sock_and_buskin",
               "j_hanging_chad", "j_selzer", "j_loyalty_card",
               "j_blackboard", "j_ramen", "j_astronomer", "j_dna", "j_hiker"):
        return 4
    if key in ("j_golden", "j_ticket", "j_business", "j_cloud_9",
               "j_delayed_grat", "j_rocket", "j_satellite", "j_to_the_moon",
               "j_reserved_parking", "j_mail", "j_faceless", "j_rough_gem",
               "j_gift", "j_todo_list", "j_matador", "j_vagabond",
               "j_diet_cola"):
        return 4 if ante <= 3 else 2
    if key in ("j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
               "j_half", "j_misprint", "j_greedy_joker", "j_lusty_joker",
               "j_wrathful_joker", "j_gluttenous_joker", "j_even_steven",
               "j_odd_todd", "j_scholar", "j_fibonacci", "j_mystic_summit",
               "j_raised_fist", "j_smiley", "j_walkie_talkie",
               "j_gros_michel", "j_popcorn", "j_swashbuckler",
               "j_shoot_the_moon", "j_onyx_agate", "j_bootstraps",
               "j_riff_raff", "j_cartomancer"):
        return 3
    if key in ("j_four_fingers", "j_shortcut", "j_smeared", "j_pareidolia",
               "j_splash", "j_invisible", "j_ring_master", "j_merry_andy",
               "j_erosion"):
        return 1
    return 2


# Tags whose effects the engine implements (immediate money/level/hand-size
# effects + Investment/Double). Shop/pack tags (Charm, Voucher, Coupon, D6,
# editions, Uncommon/Rare, Boss, Top-up, Meteor, Ethereal, Standard,
# Buffoon, Speed's shop... ) are deferred in the engine, so the policy only
# skips a blind when the offered tag is in this set.
SAFE_SKIP_TAGS = {
    "Skip Tag", "Garbage Tag", "Handy Tag", "Economy Tag", "Orbital Tag",
    "Juggle Tag", "Investment Tag", "Double Tag",
}

# Consumables usable with no targets from SHOP or SELECTING_HAND.
UNTARGETED_OK = {"c_hermit", "c_temperance", "c_black_hole", "c_judgement",
                 "c_emperor", "c_high_priestess", "c_wheel_of_fortune"}

# Targeted tarots/spectrals: deterministic target rule per key.
# ("top", k) = hand positions [0..k), ("bottom", k) = last k positions.
TARGETED_RULE = {
    "c_magician": ("top", 2), "c_empress": ("top", 2),
    "c_heirophant": ("top", 2), "c_strength": ("top", 2),
    "c_death": ("top", 2), "c_hanged_man": ("bottom", 2),
    "c_lovers": ("top", 1), "c_chariot": ("top", 1),
    "c_justice": ("top", 1), "c_devil": ("top", 1), "c_tower": ("top", 1),
    "c_star": ("top", 3), "c_moon": ("top", 3), "c_sun": ("top", 3),
    "c_world": ("top", 3), "c_aura": ("top", 1),
}


def targets_for(key: str, hand_len: int) -> list[int] | None:
    rule = TARGETED_RULE.get(key)
    if rule is None:
        return None
    where, k = rule
    if hand_len < k:
        return None
    if where == "top":
        return list(range(k))
    return list(range(hand_len - k, hand_len))


def cons_use_decision(view: dict, in_blind: bool) -> tuple[str, dict] | None:
    """Inventory consumable handling (phase0 handle_consumables ported):
    use what is usable now, sell dead weight, hold targeted cards for the
    next blind. One action per call."""
    n_cons = len(view["cons"])
    for i, c in enumerate(view["cons"]):
        key, cset = c["key"], c["set"]
        if cset == "PLANET" or key == "c_black_hole":
            return ("use", {"consumable": i})
        if key in ("c_hermit", "c_temperance"):
            return ("use", {"consumable": i})
        if key == "c_judgement" and view["joker_count"] < view["joker_limit"]:
            return ("use", {"consumable": i})
        if key in ("c_emperor", "c_high_priestess") and n_cons < view["cons_limit"]:
            return ("use", {"consumable": i})
        if key == "c_wheel_of_fortune" and any(
                e is None for e in view["joker_editions"]) and view["joker_count"] > 0:
            return ("use", {"consumable": i})
        if key in TARGETED_RULE:
            if in_blind:
                t = targets_for(key, len(view["hand"]))
                if t is not None:
                    return ("use", {"consumable": i, "targets": t})
            continue  # hold for the next blind
        # Dead weight (The Fool, unhandled spectrals...): sell it.
        return ("sell_cons", {"consumable": i})
    return None


def pack_pick_choices_v2(view: dict, cfg) -> list[tuple[int, list[int] | None]]:
    """Ranked pick list for the open pack (phase0 pack_pick_choices ported,
    spectral picks restricted to Aura/Sigil)."""
    scored: list[tuple[int, int, list[int] | None]] = []
    hand_len = len(view["hand"])
    n_cons = len(view["cons"])
    for i, item in enumerate(view["pack"]):
        key, cset = item["key"], item["set"]
        score: int = 0
        targets: list[int] | None = None
        if cset == "PLANET":
            if key == "c_black_hole":
                score = 1000
            elif key in PLANET_KEYS:
                played = (view["levels"].get(PLANET_KEYS[key]) or {}).get("played", 0)
                score = 100 + 10 * int(played)
            else:
                score = 50
        elif cset == "JOKER":
            if key in PLACEHOLDER_JOKERS or view["joker_count"] >= view["joker_limit"]:
                score = 0
            else:
                score = 10 * joker_tier(key, view["ante"])
        elif cset in ("TAROT", "SPECTRAL"):
            if key == "c_judgement" and view["joker_count"] < view["joker_limit"]:
                score = 100
            elif key == "c_hermit":
                score = 90
            elif key in ("c_high_priestess", "c_emperor") and n_cons < view["cons_limit"]:
                score = 70
            elif key == "c_temperance":
                score = 60
            elif key == "c_wheel_of_fortune" and any(
                    e is None for e in view["joker_editions"]) and view["joker_count"] > 0:
                score = 28
            elif key in TARGETED_RULE:
                base = {"c_devil": 58, "c_chariot": 56, "c_heirophant": 54,
                        "c_empress": 52, "c_magician": 40, "c_lovers": 35,
                        "c_aura": 32, "c_justice": 30, "c_sun": 27,
                        "c_star": 26, "c_moon": 26, "c_world": 26,
                        "c_hanged_man": 25, "c_death": 22,
                        "c_strength": 20}.get(key, 0)
                targets = targets_for(key, hand_len)
                score = base if targets is not None else 0
            elif key == "c_sigil" and hand_len > 0:
                score = 24
            else:
                score = 0  # Fool / risky spectrals: never picked
        else:  # standard-pack playing card
            score = 0 if cfg.skip_standard_picks else 1
        if score > 0:
            scored.append((score, i, targets))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [(i, t) for _, i, t in scored]


class CfgV2:
    def __init__(self, **kw):
        self.skip_blinds = kw.get("skip_blinds", False)
        self.buy_packs = kw.get("buy_packs", "phase0")  # phase0|all|none
        self.skip_standard_picks = kw.get("skip_standard_picks", False)
        self.force_reorder = kw.get("force_reorder", False)
        self.stop_after_ante = kw.get("stop_after_ante", 99)
        # Cheat plan (win flow): at the FIRST shop with ante >= cheat_ante,
        # inject money/jokers/planets on BOTH sides via the debug set/add
        # endpoints; every injection is itself a compared action.
        self.cheat_ante = kw.get("cheat_ante")
        self.cheat_money = kw.get("cheat_money", 200)
        self.cheat_jokers = kw.get("cheat_jokers", [])
        self.cheat_planets = kw.get("cheat_planets", [])
        # set_clear: at each blind, `set chips` to the blind requirement
        # (identical on both sides) so any legal play clears it — reaches
        # ante 8 and the win/endless transition WITHOUT depending on
        # scoring parity (jokers left empty; shops skipped). The win
        # transition is what this certifies; scoring parity is covered by
        # the other flows.
        self.set_clear = kw.get("set_clear", False)


class MemV2:
    """Per-run policy memory (deterministic function of the action/state
    history; both sides always receive the same actions)."""
    def __init__(self):
        self.shop_rerolled = False
        self.reorder_done = False
        self.types_played: list[str] = []
        self.cheat_started = False
        self.cheat_jokers_added = 0
        self.cheat_planets_added = 0
        self.sell_swap_done = False


def decide_v2(view: dict, mem: MemV2, cfg: CfgV2) -> tuple[str, dict] | None:
    state = view["state"]

    if state == "BLIND_SELECT":
        if (cfg.skip_blinds and view["on_deck"] in ("small", "big")
                and view["on_deck_tag"] in SAFE_SKIP_TAGS):
            return ("skip", {})
        return ("select", {})

    if state == "SELECTING_HAND":
        # set_clear: raise the round score to the blind requirement so the
        # next play clears it (both sides get the identical `set`).
        if cfg.set_clear and view["chips"] < view["blind_score"]:
            return ("set", {"chips": int(view["blind_score"])})
        act = cons_use_decision(view, in_blind=True)
        if act is not None:
            return act
        banned: set[str] = set()
        only: str | None = None
        if view["blind_name"] == "The Eye":
            banned = set(mem.types_played)
        elif view["blind_name"] == "The Mouth" and mem.types_played:
            only = mem.types_played[0]
        play = best_play_v2(view, banned, only)
        if play is None:
            # The Mouth/Eye restriction unsatisfiable with this hand: chase
            # it with a discard of the 5 lowest cards; if no discards are
            # left, play the best unrestricted hand (the shipped game
            # disables the play button in that case — the resulting
            # real_error ends the run, which is a legitimate soft-lock).
            if view["discards_left"] > 0:
                junk = sorted(
                    range(len(view["hand"])),
                    key=lambda i: (
                        1000 if view["hand"][i]["enh"] == "STONE"
                        else RANK_VAL.get(
                            (view["hand"][i]["key"] or "?_?").split("_")[-1], 0),
                        i))[:5]
                return ("discard", {"cards": sorted(junk)})
            play = best_play_v2(view, set(), None)
        combo, name, est = play
        need = max(0.0, view["blind_score"] - view["chips"])
        per_hand = need / max(1, view["hands_left"])
        if est < per_hand and view["discards_left"] > 0 and len(view["hand"]) > len(combo):
            junk = [i for i in range(len(view["hand"])) if i not in combo]
            junk.sort(key=lambda i: (
                1000 if view["hand"][i]["enh"] == "STONE"
                else -1 if view["hand"][i].get("hidden")  # W3: shed face-down
                else RANK_VAL.get((view["hand"][i]["key"] or "?_?").split("_")[-1], 0),
                i))
            junk = sorted(junk[:5])
            if junk:
                return ("discard", {"cards": junk})
        mem.types_played.append(name)
        return ("play", {"cards": combo})

    if state == "ROUND_EVAL":
        return ("cash_out", {})

    if state == "PACK_OPEN":
        for i, targets in pack_pick_choices_v2(view, cfg):
            return ("pack_pick", {"card": i, "targets": targets})
        return ("pack_skip", {})

    if state == "SHOP":
        money = view["money"]
        # set_clear: buy nothing, keep the joker board empty (so plays
        # score identically on both sides) — straight to the next round.
        if cfg.set_clear:
            return ("next_round", {})
        # (a) cheat plan (win flow).
        if cfg.cheat_ante is not None and view["ante"] >= cfg.cheat_ante:
            if not mem.cheat_started:
                mem.cheat_started = True
                return ("set", {"money": cfg.cheat_money})
            if mem.cheat_jokers_added < len(cfg.cheat_jokers):
                key = cfg.cheat_jokers[mem.cheat_jokers_added]
                mem.cheat_jokers_added += 1
                return ("add", {"key": key})
            if (mem.cheat_planets_added < len(cfg.cheat_planets)
                    and len(view["cons"]) < view["cons_limit"]):
                key = cfg.cheat_planets[mem.cheat_planets_added]
                mem.cheat_planets_added += 1
                return ("add", {"key": key})
        # (b) inventory consumables.
        act = cons_use_decision(view, in_blind=False)
        if act is not None:
            return act
        # (c) voucher.
        v = view["voucher"]
        if (v and money > 20 and v["cost"] <= money
                and v["key"] not in ("v_hieroglyph", "v_petroglyph")):
            return ("buy_voucher", {"voucher": 0})
        # (d) joker buy / sell-swap (phase0 try_buy_joker).
        cand = None
        for i, c in enumerate(view["shop_cards"]):
            if c["set"] != "JOKER" or c["key"] in PLACEHOLDER_JOKERS:
                continue
            t = joker_tier(c["key"], view["ante"])
            if t <= 0:
                continue
            if cand is None or t > cand[1] or (t == cand[1] and c["cost"] < cand[2]):
                cand = (i, t, c["cost"])
        if cand is not None:
            i, tier, cost = cand
            if view["joker_count"] < view["joker_limit"]:
                strong = tier >= 4 or view["joker_count"] < 3
                if cost <= money and (strong or money - cost >= 25):
                    return ("buy_card", {"card": i})
            elif tier >= 3 and not mem.sell_swap_done:
                worst, wt = None, 99
                for j, key in enumerate(view["joker_keys"]):
                    jt = -1 if key in PLACEHOLDER_JOKERS else joker_tier(key, view["ante"])
                    if jt < wt:
                        worst, wt = j, jt
                if worst is not None and tier > wt:
                    mem.sell_swap_done = True  # one swap per shop
                    return ("sell_joker", {"joker": worst})
        # (e) shop consumable row: planets + Hermit (buy now, auto-used by
        # (b) on the next action).
        if len(view["cons"]) < view["cons_limit"]:
            for i, c in enumerate(view["shop_cards"]):
                if c["set"] == "PLANET" and (money - c["cost"] >= 15 or view["ante"] <= 2):
                    if c["cost"] <= money:
                        return ("buy_cons", {"card": i})
                if c["key"] == "c_hermit" and money >= 10 and c["cost"] <= money:
                    return ("buy_cons", {"card": i})
        # (f) packs.
        if cfg.buy_packs != "none":
            for i, p in enumerate(view["packs"]):
                cost, key = p["cost"], p["key"]
                after = money - cost
                if cost > money:
                    continue
                if cfg.buy_packs == "all":
                    return ("buy_pack", {"pack": i})
                kind = ("Celestial" if "celestial" in key else
                        "Arcana" if "arcana" in key else
                        "Spectral" if "spectral" in key else
                        "Standard" if "standard" in key else "Buffoon")
                want = ((kind == "Celestial" and (after >= 15 or view["ante"] <= 2))
                        or (kind == "Arcana" and after >= 20)
                        or (kind == "Buffoon"
                            and view["joker_count"] < view["joker_limit"]
                            and (after >= 25 or view["joker_count"] < 2)))
                if want:
                    return ("buy_pack", {"pack": i})
        # (g) reroll (phase0: rich + free slot + weak shop, once per shop).
        weak = all(
            c["set"] != "JOKER" or c["key"] in PLACEHOLDER_JOKERS
            or joker_tier(c["key"], view["ante"]) < 3
            for c in view["shop_cards"])
        if (not mem.shop_rerolled and money >= 15
                and view["joker_count"] < view["joker_limit"] and weak):
            mem.shop_rerolled = True
            return ("reroll", {})
        # (h) joker reorder (rearrange coverage).
        if cfg.force_reorder and not mem.reorder_done and view["joker_count"] >= 2:
            mem.reorder_done = True
            return ("rearrange_jokers",
                    {"order": list(range(view["joker_count"] - 1, -1, -1))})
        return ("next_round", {})

    return None  # GAME_OVER / won / unknown


def reset_round_mem(mem: MemV2):
    mem.types_played = []


def reset_shop_mem(mem: MemV2):
    mem.shop_rerolled = False
    mem.reorder_done = False
    mem.sell_swap_done = False


SCENARIOS = {
    "base": {},
    "packflow": {"buy_packs": "all"},
    "packskip": {"buy_packs": "all", "skip_standard_picks": True},
    "skipflow": {"skip_blinds": True},
    "sellflow": {"force_reorder": True, "stop_after_ante": 3},
    "bossflow": {"stop_after_ante": 2, "buy_packs": "none"},
    "bossflow3": {"stop_after_ante": 3},
    "winflow": {
        "cheat_ante": 1, "cheat_money": 250, "force_reorder": True,
        "cheat_jokers": ["j_cavendish", "j_cavendish", "j_cavendish",
                         "j_cavendish"],
        "cheat_planets": (["c_mercury"] * 12 + ["c_uranus"] * 6
                          + ["c_venus"] * 6),
    },
    # Win/endless transition + full boss sweep: set-chips clears every
    # blind (empty jokers, shops skipped), so it reaches ante 8, kills the
    # showdown boss, and hits won=true on both sides identically.
    "winset": {"set_clear": True, "buy_packs": "none"},
}


# ---------------------------------------------------------------------------
# v2: certified run (lockstep, full-state diff after every action)
# ---------------------------------------------------------------------------


def run_seed_v2(seed: str, unlocked: list[str], max_actions: int,
                log_path: Path, cfg: CfgV2, stop_on_mismatch: int = 12) -> dict:
    eng = EngineProc()
    log = log_path.open("w", encoding="utf-8")
    result = {"seed": seed, "actions": 0, "mismatch_actions": 0,
              "mismatches": [], "outcome": "?", "started": time.time(),
              "flows": {}}
    flows = result["flows"]

    def emit(rec: dict):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def bump(k):
        flows[k] = flows.get(k, 0) + 1

    try:
        gs = rpc("gamestate")
        if gs.get("state") != "MENU":
            rpc("menu")
        rpc("start", {"deck": "RED", "stake": "WHITE", "seed": seed})
        real_raw = rpc("gamestate")
        eng_raw = eng.call({"cmd": "new_run", "seed": seed, "unlocked": unlocked,
                        "discovered": read_profile_discovered()})

        mem = MemV2()
        action_label = "start"
        n = 0
        while True:
            nr, ne = norm_real(real_raw), norm_engine(eng_raw)
            mismatches = diff_states(nr, ne)
            emit({"n": n, "action": action_label,
                  "real_state": real_raw.get("state"),
                  "mismatches": mismatches, "real": nr, "engine": ne})
            if mismatches:
                result["mismatch_actions"] += 1
                result["mismatches"].append(
                    {"n": n, "action": action_label, "diffs": mismatches})
                print(f"[{seed}] MISMATCH at #{n} {action_label}: "
                      f"{mismatches[:4]}", flush=True)
                if result["mismatch_actions"] >= stop_on_mismatch:
                    result["outcome"] = "aborted_mismatch"
                    break

            if real_raw.get("won"):
                result["outcome"] = "won"
                break
            if real_raw.get("state") == "GAME_OVER":
                result["outcome"] = "game_over"
                break
            if (real_raw.get("ante_num") or 1) > cfg.stop_after_ante:
                result["outcome"] = f"stopped_ante>{cfg.stop_after_ante}"
                break
            if n >= max_actions:
                result["outcome"] = "max_actions"
                break
            if time.time() - result["started"] > 2400:
                result["outcome"] = "time_budget"
                break

            view = view_from_real(real_raw)
            act = decide_v2(view, mem, cfg)
            if act is None:
                result["outcome"] = f"stopped_{real_raw.get('state')}"
                break
            action, params = act
            if action == "select" or action == "skip":
                reset_round_mem(mem)
            if action == "cash_out":
                reset_shop_mem(mem)
            bump(action)
            if action == "pack_pick":
                bump("pack_pick_targets" if params.get("targets") else
                     "pack_pick_plain")

            action_label = f"{action}:{params}" if params else action
            try:
                if action == "cash_out":
                    # W1 workaround, adaptive form: the round-eval 'bottom'
                    # row assigns G.GAME.current_round.dollars atomically
                    # but asynchronously; cash_out pays whatever is there
                    # at call time (previously a fixed 2.5 s sleep, which
                    # under-waits when the window is unfocused/throttled).
                    # round.dollars is exposed via the harness's balatrobot
                    # gamestate patch; poll until it leaves the previous
                    # round's stale total (equal totals pay correctly
                    # anyway, so the timeout fallback is benign).
                    prev = mem.__dict__.setdefault("prev_payout", 0.0)
                    deadline = time.time() + 20.0
                    payout = prev
                    while time.time() < deadline:
                        payout = ((rpc("gamestate").get("round") or {})
                                  .get("dollars", 0.0))
                        if payout != prev:
                            break
                        time.sleep(0.4)
                    mem.prev_payout = payout
                    time.sleep(0.3)
                if action == "use":
                    # W4: a consumable created by a pack pick (High
                    # Priestess / Emperor) reports can_use_consumeable =
                    # false while its materialize animation still runs;
                    # retry until it settles.
                    for attempt in range(6):
                        try:
                            real_call(action, params)
                            break
                        except Exception as e:
                            if "cannot be used at this time" in str(e) and attempt < 5:
                                time.sleep(1.5)
                                continue
                            raise
                else:
                    real_call(action, params)
                # W2: the skip endpoint returns when the blind flips to
                # SKIPPED, but the taken tag's immediate effects
                # (ease_dollars for Skip/Garbage/Handy/Economy, the
                # Orbital level_up) are still queued events — sample after
                # they settle (4 s real; generous because an unfocused
                # window throttles the event clock).
                if action == "skip":
                    time.sleep(4.0)
                real_raw = rpc("gamestate")
            except Exception as e:
                result["outcome"] = f"real_error:{e}"
                emit({"n": n + 1, "action": action_label, "error": str(e)})
                break
            try:
                eng_raw = eng.call(engine_cmd(action, params))
            except Exception as e:
                result["outcome"] = f"engine_error:{e}"
                emit({"n": n + 1, "action": action_label, "engine_error": str(e)})
                break
            n += 1
            result["actions"] = n
    finally:
        result["elapsed_s"] = round(time.time() - result["started"], 1)
        emit({"summary": {k: v for k, v in result.items() if k != "mismatches"},
              "mismatch_count": len(result["mismatches"])})
        log.close()
        eng.close()
    return result


# ---------------------------------------------------------------------------
# v2: engine-only dry run (tuning + seed hunting; no real game needed)
# ---------------------------------------------------------------------------


def dry_run_seed_v2(seed: str, unlocked: list[str], max_actions: int,
                    cfg: CfgV2, eng: EngineProc | None = None) -> dict:
    own = eng is None
    if own:
        eng = EngineProc()
    info = {"seed": seed, "actions": 0, "outcome": "?", "max_ante": 1,
            "flows": {}, "bosses_fought": [], "tags_offered": set(),
            "packs_bought": []}
    try:
        es = eng.call({"cmd": "new_run", "seed": seed, "unlocked": unlocked,
                        "discovered": read_profile_discovered()})
        mem = MemV2()
        n = 0
        while n < max_actions:
            view = view_from_engine(es)
            info["max_ante"] = max(info["max_ante"], view["ante"])
            if view["state"] == "BLIND_SELECT" and view["on_deck_tag"]:
                info["tags_offered"].add(view["on_deck_tag"])
            if view["won"]:
                info["outcome"] = "won"
                break
            if view["state"] == "GAME_OVER":
                info["outcome"] = "game_over"
                break
            if view["ante"] > cfg.stop_after_ante:
                info["outcome"] = f"stopped_ante>{cfg.stop_after_ante}"
                break
            act = decide_v2(view, mem, cfg)
            if act is None:
                info["outcome"] = f"stopped_{view['state']}"
                break
            action, params = act
            if action in ("select", "skip"):
                reset_round_mem(mem)
                if action == "select" and view["on_deck"] == "boss":
                    info["bosses_fought"].append(es["blinds"]["boss"]["name"])
            if action == "cash_out":
                reset_shop_mem(mem)
            if action == "buy_pack":
                info["packs_bought"].append(view["packs"][params["pack"]]["key"])
            if action == "pack_pick" and params.get("targets"):
                info["flows"]["pack_pick_targets"] = \
                    info["flows"].get("pack_pick_targets", 0) + 1
            if action == "skip":
                info.setdefault("tags_taken", []).append(view["on_deck_tag"])
            info["flows"][action] = info["flows"].get(action, 0) + 1
            try:
                es = eng.call(engine_cmd(action, params))
            except RuntimeError as e:
                # e.g. The Mouth soft-lock: the shipped game's play button
                # would be equally disabled — a dead (but legal) position.
                info["outcome"] = f"refused:{action}"
                info["refused_detail"] = str(e)
                break
            n += 1
        info["actions"] = n
        if info["outcome"] == "?":
            info["outcome"] = "max_actions"
    finally:
        if own:
            eng.close()
    info["tags_offered"] = sorted(info["tags_offered"])
    return info


def boss_schedules(seeds: list[str]) -> dict[str, list[str]]:
    """Per-seed boss schedules ante 1..8 (play-independent draws)."""
    eng = EngineProc()
    out = {}
    try:
        for seed in seeds:
            resp = eng.call({"cmd": "boss_schedule", "seed": seed, "antes": 8})
            out[seed] = resp.get("bosses", [])
    finally:
        eng.close()
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(DEFAULT_SEEDS))
    ap.add_argument("--max-actions", type=int, default=400)
    ap.add_argument("--out", default=str(LOGS))
    ap.add_argument("--dry-run", action="store_true",
                    help="engine-only (v1 policy tuning; no real game)")
    ap.add_argument("--scenario", default=None,
                    help="v2 scenario name (see SCENARIOS); enables the "
                         "v2 policy for live and --dry-run runs")
    ap.add_argument("--hunt-bosses", action="store_true",
                    help="print boss schedules for --seeds (engine only)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not REPLAY_CLI.exists():
        sys.exit(f"replay_cli not built: {REPLAY_CLI}")

    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]

    if args.hunt_bosses:
        for seed, bosses in boss_schedules(seeds).items():
            print(seed, ",".join(bosses), flush=True)
        return

    cfg = CfgV2(**SCENARIOS[args.scenario]) if args.scenario else None

    if args.dry_run:
        unlocked = read_profile_unlocks()
        eng = EngineProc() if cfg else None
        try:
            for seed in seeds:
                if cfg:
                    r = dry_run_seed_v2(seed, unlocked, args.max_actions,
                                        CfgV2(**SCENARIOS[args.scenario]), eng)
                else:
                    r = dry_run_seed(seed, unlocked, args.max_actions)
                print(json.dumps(r), flush=True)
        finally:
            if eng:
                eng.close()
        return

    ensure_server()

    unlocked = read_profile_unlocks()
    print(f"[cert] profile unlocks: {len(unlocked)} keys", flush=True)
    (out_dir / "profile_unlocks.json").write_text(json.dumps(unlocked, indent=1))

    results = []
    for seed in seeds:
        print(f"[cert] === seed {seed} scenario={args.scenario} ===", flush=True)
        try:
            if cfg is not None:
                res = run_seed_v2(seed, unlocked, args.max_actions,
                                  out_dir / f"v2_{args.scenario}_{seed}.jsonl",
                                  CfgV2(**SCENARIOS[args.scenario]))
            else:
                res = run_seed(seed, unlocked, args.max_actions,
                               out_dir / f"{seed}.jsonl")
        except Exception as e:
            res = {"seed": seed, "outcome": f"harness_error:{e}",
                   "actions": 0, "mismatches": [], "mismatch_actions": 0}
            print(f"[cert] seed {seed} harness error: {e}", flush=True)
        results.append(res)
        print(f"[cert] seed {seed}: {res['outcome']}, {res['actions']} actions, "
              f"{len(res['mismatches'])} mismatch-actions, "
              f"{res.get('elapsed_s', '?')}s flows={res.get('flows')}", flush=True)
        tag = f"v2_{args.scenario}_summary.json" if cfg else "summary.json"
        (out_dir / tag).write_text(
            json.dumps([{k: v for k, v in r.items() if k != "mismatches"}
                        for r in results], indent=1))

    print("[cert] done.", flush=True)
    for r in results:
        print(f"  {r['seed']}: {r['outcome']} actions={r['actions']} "
              f"mismatch_actions={r.get('mismatch_actions', '?')}")


if __name__ == "__main__":
    main()
