"""watch_play.py -- watch the current net play a run inside the ACTUAL shipped
Balatro game, one move per SPACE press (env revision 5, any stake, Gold by
default).

Architecture
------------
* BRAIN: the net (evalkit.load_policy, CPU) on its own packed path, exactly as
  evalkit.run_panel plays a panel: a ONE-LANE BalatroVecEnv bound to packed
  buffers, the same k-bucket / ext-row choice, bf16 autocast, the move-joker
  loop guard and the forbidden-type fallback. A single BalatroEnv with the same
  config is stepped with the same action: it gives the real hand positions of
  the action (`to_real_action`, the hand window / reach translation) and the
  per-move info (score of the play, blind requirement). After every move the
  two brain engines' observations are compared field by field ("brain mirror").
* DISPLAY: the real game, driven over balatrobot's JSON-RPC.
* LOCKSTEP ENGINE: replay_cli (engine/examples/replay_cli.rs) replays every
  move with the env's own automatic arrangements (card order, Death targets,
  joker order) and dumps the keyed state; that dump is diffed against the real
  game's gamestate after every move (stickers, vouchers and Gold rules
  included), and its scalars / joker row against the brain.

What env revision 5 does on its own, and how the real game gets it
--------------------------------------------------------------------
* auto_card_order (best played / held order before a play): replay_cli
  `card_order` computes the same arrangement, the real hand is dragged with
  balatrobot `rearrange {hand}`, then the play is sent.
* ordered_targets (Death copies its second target): replay_cli
  `death_targets`, real `rearrange {hand}` before `use` / `pack`.
* auto_order (joker-order macro after every action): replay_cli runs the same
  searches after every move and reports the permutation; real
  `rearrange {jokers}` (the mod's rearrange is widened to the blind-select and
  round-eval screens, where the game lets you drag jokers too).
* reach (a card outside the 10-card window brought in): no game action; the
  following play / discard is sent in real hand positions (to_real_action).
* reroll_boss: the mod endpoint `reroll_boss` added for this tool.

Controls (live): SPACE = next move, 'a' = autoplay on/off, 'q' = quit.
--dry-run plays the whole run on the engines only (no game needed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "engine-py" / "python", ROOT / "harness"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import replay_cert as rc  # noqa: E402
from evalkit import eval_env_extra, load_policy  # noqa: E402
from policy import (  # noqa: E402
    IP_TYPE, actions_to_dicts, needy_count_np, pick_ext, pick_k, token_counts_np,
    unpack_ipack_np,
)

# --- OpenSSL-safe RPC (urllib can hard-abort on some Windows Pythons) ------
import http.client as _httpclient  # noqa: E402
from urllib.parse import urlsplit as _urlsplit  # noqa: E402


def _rpc_httpclient(method, params=None, timeout=180.0):
    u = _urlsplit(rc.URL)
    conn = _httpclient.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        body = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}, "id": 1})
        conn.request("POST", u.path or "/", body=body, headers={"Content-Type": "application/json"})
        out = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    if "error" in out:
        raise RuntimeError(f"{method}: {out['error']}")
    return out["result"]


rc.rpc = _rpc_httpclient

# replay_cli built at the current HEAD (cargo build --release --example replay_cli, in engine/).
_DEFAULT_CLI = ROOT / "engine" / "target" / "release" / "examples" / ("replay_cli.exe" if os.name == "nt" else "replay_cli")
rc.REPLAY_CLI = Path(os.environ.get("REPLAY_CLI") or (_DEFAULT_CLI if _DEFAULT_CLI.exists() else rc.REPLAY_CLI))

DEFAULT_CKPT = ROOT / "training" / "local" / "pL" / "checkpoints" / "model_650M.pt"
STAKES = ["WHITE", "RED", "GREEN", "BLACK", "BLUE", "PURPLE", "ORANGE", "GOLD"]

_SPEC = be.env_spec()
N_SHOP = _SPEC["N_SHOP"]                      # 9
SHOP_VOUCHER_ROW = _SPEC["SHOP_VOUCHER_ROW"]  # 6
SHOP_EXTRA_VOUCHER_ROW0 = 4                   # engine-py/src/spec.rs
N_EXTRA_VOUCHER_ROWS = 2                      # engine-py/src/spec.rs
ACTION_NAMES = list(_SPEC["ACTION_TYPES"])
(A_SELECT, A_SKIP, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE, A_MOVE_J, A_BUY, A_BUY_USE,
 A_REROLL, A_OPEN_PACK, A_PICK, A_SKIP_PACK, A_CASH_OUT, A_END_SHOP) = range(16)
A_REROLL_BOSS, A_REACH = _SPEC["A_REROLL_BOSS"], _SPEC["A_REACH"]

_MB = P.PACKED["mask_b"]
_TYPE_OFF = _MB["action_type_mask"]["offset"]

_CAT_KEYS = list(be.catalog_keys())
_CAT_NAME = dict(zip(_CAT_KEYS, be.catalog_names()))
_SUIT = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
_PLAYING_RE = re.compile(r"^[SHDC]_")
_BE_STATE = {"BlindSelect": "BLIND_SELECT", "SelectingHand": "SELECTING_HAND",
             "RoundEval": "ROUND_EVAL", "Shop": "SHOP", "GameOver": "GAME_OVER",
             "PackOpen": "PACK_OPEN"}


class StopRun(Exception):
    """The run cannot continue in lockstep (reason in the message)."""


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def norm_state(s: str) -> str:
    if s in _BE_STATE:
        return _BE_STATE[s]
    if s in rc.ENGINE_PACK_STATES or s == "SMODS_BOOSTER_OPENED":
        return "PACK_OPEN"
    return s


def card_str(key) -> str:
    if not key or "_" not in str(key):
        return str(key)
    suit, rank = key.split("_", 1)
    return ("10" if rank == "T" else rank) + _SUIT.get(suit, suit)


def item_name(center: str, key: str | None = None) -> str:
    if key and key != center and _PLAYING_RE.match(key):
        return card_str(key)
    return _CAT_NAME.get(center, center)


def stickers_of(c: dict) -> str:
    s = [n for n in ("eternal", "perishable", "rental") if c.get(n)]
    return f" [{'/'.join(s)}]" if s else ""


def shop_card_kind(c: dict) -> str:
    """Engine Action::Buy routing (center_set): joker | cons | pcard."""
    center = c.get("center") or c.get("key") or ""
    if center.startswith("j_"):
        return "joker"
    if center.startswith(("c_",)) and center != "c_base":
        return "cons"
    return "pcard"


# ---------------------------------------------------------------------------
# Profile unlocks -> env unlock mode
# ---------------------------------------------------------------------------


def profile_unlock_mode(cfg_base: dict) -> tuple[str, list, list, str]:
    """(unlock_mode, unlocked, discovered, note) for the ACTIVE game profile.
    The env takes no explicit unlock set (only 'fresh' / 'full' / 'random'), so
    the profile must be exactly fresh or exactly full in what the engine models:
    the 45 unlockable jokers, the 16 tier-2 vouchers and the 5 discoverable tag
    centers. Anything else raises StopRun."""
    full = be.BalatroEnv({**cfg_base, "unlock_mode": "full"})
    full.reset("PROFILE0")
    inf = full.info()
    jok, vou = list(inf["unlock_keys"]), list(inf.get("unlock_voucher_keys") or [])
    tags = list(inf.get("discovered_tag_centers") or [])
    unl = set(rc.read_profile_unlocks())
    dis = set(rc.read_profile_discovered())
    have_u = [k for k in jok + vou if k in unl]
    have_d = [k for k in tags if k in dis]
    n_all = len(jok) + len(vou) + len(tags)
    n_have = len(have_u) + len(have_d)
    note = (f"profile: {len([k for k in jok if k in unl])}/{len(jok)} unlockable jokers, "
            f"{len([k for k in vou if k in unl])}/{len(vou)} tier-2 vouchers, "
            f"{len(have_d)}/{len(tags)} discoverable tag centers")
    if n_have == 0:
        return "fresh", [], [], note
    if n_have == n_all:
        return "full", have_u, have_d, note
    raise StopRun(note + " -- a partial profile: the env can only be 'fresh' or 'full' "
                  "(no explicit unlock set), so the brain would see other shop pools than the "
                  "game. Switch the game to a fresh (or a fully unlocked) profile.")


# ---------------------------------------------------------------------------
# Brain
# ---------------------------------------------------------------------------


class Brain:
    """The net on the packed path of a one-lane BalatroVecEnv (evalkit.run_panel
    semantics) + a single BalatroEnv mirror for real positions and info."""

    def __init__(self, pol, cfg: dict, seed: str, amp: bool, guard_moves: int = 2):
        self.pol = pol
        self.cfg = cfg
        self.amp = amp
        self.guard_moves = guard_moves
        self.vec = be.BalatroVecEnv(1, cfg, threads=1)
        self.host, self.arrays = P.alloc_buffers(1, pin_memory=False)
        self.vec.bind_buffers(self.arrays)
        self.vec.reset_arrays([seed])
        self.env = be.BalatroEnv(cfg)
        self.env.reset(seed)
        self.consec = 0
        self.last_value = float("nan")
        self.fallbacks = 0

    def choose(self):
        """Returns (ip row, window-space action dict for the env, fallback?)."""
        arr = self.arrays
        if self.guard_moves >= 0 and self.consec >= self.guard_moves:
            arr["mask_b"][0, _TYPE_OFF + A_MOVE_J] = 0
        obs_np = P.obs_dict(arr["obs_f"], arr["obs_i"])
        k = pick_k(int(token_counts_np(obs_np).max()), self.pol.k_buckets)
        obs_t = P.obs_dict(self.host["obs_f"], self.host["obs_i"])
        masks_t = P.mask_dict(self.host["mask_b"], self.host["mask_i"])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.amp), \
                self.pol.with_ext(pick_ext(needy_count_np(obs_np), 1)):
            ipack, fpack = self.pol.act_packed(obs_t, masks_t, True, k_tokens=k)
        ip = ipack.numpy().copy()
        self.last_value = float(fpack[0, 2])
        t = int(ip[0, IP_TYPE])
        if t >= 0 and arr["mask_b"][0, _TYPE_OFF + t] == 0:
            ip[0, IP_TYPE] = -1   # evalkit guard: a type the env's mask forbids -> env fallback
        fb = int(ip[0, IP_TYPE]) < 0
        if fb:
            self.fallbacks += 1
            a = dict(self.env.legal_actions()[0])
        else:
            a = actions_to_dicts(*unpack_ipack_np(ip), obs_np["consumables_id"], obs_np["pack_id"])[0]
        return ip, a, fb

    def step(self, ip, a: dict):
        t = int(ip[0, IP_TYPE])
        self.consec = self.consec + 1 if t == A_MOVE_J else 0
        a_type, a_sub, a_ptr, a_tgt, a_ntgt = (np.ascontiguousarray(x) for x in unpack_ipack_np(ip))
        self.vec.step_arrays(a_type, a_sub, a_ptr, a_tgt, a_ntgt)
        return self.env.step(a)

    def mirror_diff(self) -> list[str]:
        """Field-by-field equality of the two brain engines' observations."""
        a = P.obs_dict(self.arrays["obs_f"], self.arrays["obs_i"])
        b = self.env.obs()
        out = []
        for k, v in b.items():
            if k not in a:
                continue
            x, y = np.asarray(a[k][0]), np.asarray(v)
            if x.shape != y.shape or not np.array_equal(x.astype(np.float64), y.astype(np.float64)):
                out.append(k)
        return out

    def joker_ids(self) -> list[int]:
        o = self.env.obs()
        return [int(x) for x in np.asarray(o["jokers_id"]) if int(x) > 0]


# ---------------------------------------------------------------------------
# Lockstep engine
# ---------------------------------------------------------------------------


class Lockstep:
    def __init__(self, seed, stake, deck_key, unlocked, discovered, auto_order: bool):
        self.p = rc.EngineProc()
        self.es = self.p.call({"cmd": "new_run", "seed": seed, "unlocked": unlocked,
                               "discovered": discovered, "stake": stake, "deck_key": deck_key,
                               "auto_order": auto_order})

    def call(self, obj: dict) -> dict:
        d = self.p.call(obj)
        self.es = d
        return d

    def close(self):
        self.p.close()


# ---------------------------------------------------------------------------
# Real game
# ---------------------------------------------------------------------------


def _call_settle(method, params=None, tries=6, delay=0.6):
    """rpc with retry for the transient 'cannot ... at this time' races."""
    for k in range(tries):
        try:
            return rc.rpc(method, params or {})
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if k < tries - 1 and ("at this time" in msg or "not ready" in msg or "locked" in msg):
                time.sleep(delay)
                continue
            raise


def settle_gamestate(tries=12, delay=0.35):
    """gamestate once money stops changing (payout tweens)."""
    gs = rc.rpc("gamestate")
    prev = gs.get("money")
    for _ in range(tries):
        time.sleep(delay)
        gs = rc.rpc("gamestate")
        if gs.get("money") == prev:
            return gs
        prev = gs.get("money")
    return gs


def real_rearrange(kind: str, perm: list[int]):
    _call_settle("rearrange", {kind: [int(x) for x in perm]})
    time.sleep(0.2)   # one or two frames: align_cards re-seats T.x from the new order


# ---------------------------------------------------------------------------
# Normalisers (July cert schema + what Gold and env revision 5 add)
# ---------------------------------------------------------------------------


def _mod(c):
    return rc.mod_of(c)


def norm_real_x(gs: dict) -> dict:
    d = rc.norm_real(gs)
    st = gs.get("state")
    jok = (gs.get("jokers") or {}).get("cards") or []
    for j, c in zip(d["jokers"], jok):
        m = _mod(c)
        cst = c.get("state") or {}
        if isinstance(cst, list):
            cst = {}
        j["eternal"] = bool(m.get("eternal"))
        j["perishable"] = m.get("perishable")          # perish_tally when > 0
        j["rental"] = bool(m.get("rental"))
        j["debuff"] = bool(cst.get("debuff"))
    d["stake"] = gs.get("stake")
    d["used_vouchers"] = sorted((gs.get("used_vouchers") or {}).keys()) \
        if isinstance(gs.get("used_vouchers"), dict) else []
    if st == "SHOP" and d.get("shop") is not None:
        cards = (gs.get("shop") or {}).get("cards") or []
        for x, c in zip(d["shop"]["cards"], cards):
            m = _mod(c)
            x.update(eternal=bool(m.get("eternal")), perishable=bool(m.get("perishable")),
                     rental=bool(m.get("rental")))
        d["shop"]["vouchers"] = [
            {"key": v.get("key"), "cost": float((v.get("cost") or {}).get("buy", 0))}
            for v in ((gs.get("vouchers") or {}).get("cards") or [])]
    if d.get("pack") is not None:
        cards = (gs.get("pack") or {}).get("cards") or []
        for x, c in zip(d["pack"], cards):
            m = _mod(c)
            x.update(eternal=bool(m.get("eternal")), perishable=bool(m.get("perishable")),
                     rental=bool(m.get("rental")))
    return d


def norm_engine_x(es: dict) -> dict:
    d = rc.norm_engine(es)
    for j, e in zip(d["jokers"], es["jokers"]):
        j.update(eternal=bool(e.get("eternal")), perishable=e.get("perishable"),
                 rental=bool(e.get("rental")), debuff=bool(e.get("debuff")))
    d["stake"] = STAKES[int(es["stake"]) - 1] if es.get("stake") else None
    d["used_vouchers"] = sorted(es.get("used_vouchers") or [])
    if d.get("shop") is not None:
        for x, c in zip(d["shop"]["cards"], es["shop"]["cards"]):
            x.update(eternal=bool(c.get("eternal")), perishable=bool(c.get("perishable")),
                     rental=bool(c.get("rental")))
        d["shop"]["vouchers"] = [{"key": v["key"], "cost": float(v["cost"])}
                                 for v in es["shop"].get("vouchers") or []]
    if d.get("pack") is not None:
        for x, c in zip(d["pack"], es["pack"]["cards"]):
            x.update(eternal=bool(c.get("eternal")), perishable=bool(c.get("perishable")),
                     rental=bool(c.get("rental")))
    return d


_CHIPS_RE = re.compile(r"^\s*\.chips: real=(\S+) engine=(\S+)")


def classify_diffs(diffs: list[str]) -> tuple[list[str], list[str]]:
    """(differences to report, chip readbacks to log only). A round score that differs by at most 1 is float
    noise of the shipped game (DK21E68P moves 92 / 93, real 4629 vs 4628, with Ramen at x_mult 1.7999999999999998 in the
    vanilla oracle, which agrees with the engine to the chip; cause not pinned down); any larger chip difference is a REAL scoring difference and counts
    (until 29.28 every chip difference was dropped here, which hid The Flint: the shipped game does not halve)."""
    structural, readback = [], []
    for d in diffs:
        m = _CHIPS_RE.match(d)
        if m:
            try:
                if abs(float(m.group(1)) - float(m.group(2))) <= 1.0:
                    readback.append(d)
                    continue
            except ValueError:
                pass
        structural.append(d)
    return structural, readback


def diff_real(gs: dict, es: dict) -> list[str]:
    r, e = norm_real_x(gs), norm_engine_x(es)
    if r.get("state") == "GAME_OVER" and e.get("state") == "GAME_OVER":
        # N16: losing to the win ante's boss sets G.GAME.won = true in the game
        # (state_events.lua:111-114 runs before the game-over branch); the run is
        # over either way, the engine keeps won = false (seen live on SCANG001).
        r["won"] = e["won"]
    return rc.diff_states(r, e)


# ---------------------------------------------------------------------------
# One move: plan, describe, execute
# ---------------------------------------------------------------------------


def buy_target(i: int, es: dict) -> tuple[str, int]:
    """Engine Action::Buy(i) -> ("voucher", k) | ("joker"/"cons"/"pcard", i)."""
    shop = es.get("shop") or {}
    cards = shop.get("cards") or []
    if i == SHOP_VOUCHER_ROW:
        return "voucher", 0
    if i >= N_SHOP:
        return "voucher", 1 + N_EXTRA_VOUCHER_ROWS + (i - N_SHOP)
    if i >= SHOP_EXTRA_VOUCHER_ROW0 and i >= len(cards):
        return "voucher", 1 + (i - SHOP_EXTRA_VOUCHER_ROW0)
    return shop_card_kind(cards[i]), i


def is_aura_blind_miss(a: dict, es: dict) -> bool:
    """Env revision 5 `aura_blind_miss`: Aura on a face-down card that already has
    an edition is a no-op step (the game's Use button stays disabled)."""
    t = int(a["type"])
    tg = a.get("targets") or []
    if t == A_USE:
        cons = es.get("consumables") or []
        key = cons[a["index"]]["key"] if a["index"] < len(cons) else ""
    elif t == A_PICK:
        pc = (es.get("pack") or {}).get("cards") or []
        key = pc[a["index"]]["center"] if a["index"] < len(pc) else ""
    else:
        return False
    hand = es.get("hand") or []
    return (key == "c_aura" and len(tg) == 1 and tg[0] < len(hand)
            and hand[tg[0]]["hidden"] and hand[tg[0]]["edition"] is not None)


def is_death(a: dict, es: dict) -> bool:
    t = int(a["type"])
    if len(a.get("targets") or []) != 2:
        return False
    if t == A_USE:
        cons = es.get("consumables") or []
        return a["index"] < len(cons) and cons[a["index"]]["key"] == "c_death"
    if t == A_PICK:
        pc = (es.get("pack") or {}).get("cards") or []
        return a["index"] < len(pc) and pc[a["index"]]["center"] == "c_death"
    return False


def blind_line(es: dict) -> str:
    b = es.get("blind")
    st = norm_state(es.get("state", "?"))
    if b and st in ("SELECTING_HAND", "ROUND_EVAL"):
        return f"{b['name']} {int(es.get('chips', 0)):,}/{int(b['chips']):,}"
    return {"BLIND_SELECT": "blind select", "SHOP": "shop", "PACK_OPEN": "pack",
            "ROUND_EVAL": "round won", "GAME_OVER": "game over"}.get(st, st)


def describe(a: dict, es: dict) -> str:
    """The move in plain words (from the pre-move lockstep dump)."""
    t = int(a["type"])
    hand = es.get("hand") or []
    jok = es.get("jokers") or []
    cons = es.get("consumables") or []
    shop = es.get("shop") or {}
    pk = (es.get("pack") or {}).get("cards") or []
    cards = lambda idx: " ".join(card_str(hand[i]["key"]) for i in idx if i < len(hand))  # noqa: E731
    if t == A_SELECT:
        for k in ("small", "big", "boss"):
            b = (es.get("blinds") or {}).get(k) or {}
            if b.get("status") == "SELECT":
                nm = b["name"] if b["name"].startswith("The ") else "the " + b["name"]
                return f"plays {nm} (needs {int(b['score']):,})"
        return "selects the blind"
    if t == A_SKIP:
        for k in ("small", "big"):
            b = (es.get("blinds") or {}).get(k) or {}
            if b.get("status") == "SELECT":
                return f"skips the {b['name']} for the {b.get('tag') or '?'}"
        return "skips the blind"
    if t == A_PLAY:
        return f"plays {cards(a['cards'])}"
    if t == A_DISCARD:
        return f"discards {cards(a['cards'])}"
    if t == A_SELL_J:
        j = jok[a["index"]] if a["index"] < len(jok) else {}
        return f"sells {item_name(j.get('key', '?'))} (+${int(j.get('sell', 0))})"
    if t == A_SELL_C:
        c = cons[a["index"]] if a["index"] < len(cons) else {}
        return f"sells {item_name(c.get('key', '?'))} (+${int(c.get('sell', 0))})"
    if t == A_USE:
        c = cons[a["index"]] if a["index"] < len(cons) else {}
        tg = a.get("targets") or []
        return f"uses {item_name(c.get('key', '?'))}" + (f" on {cards(tg)}" if tg else "")
    if t == A_MOVE_J:
        j = jok[a["index"]] if a["index"] < len(jok) else {}
        return f"moves {item_name(j.get('key', '?'))} to joker slot {a['to'] + 1}"
    if t == A_BUY:
        kind, k = buy_target(int(a["index"]), es)
        if kind == "voucher":
            vs = shop.get("vouchers") or []
            v = vs[k] if k < len(vs) else {}
            return f"buys the voucher {item_name(v.get('key', '?'))} (${int(v.get('cost', 0))})"
        c = (shop.get("cards") or [])[k]
        ed = f" {c['edition'].lower()}" if c.get("edition") else ""
        return f"buys{ed} {item_name(c['center'], c.get('key'))}{stickers_of(c)} (${int(c['cost'])})"
    if t == A_BUY_USE:
        c = (shop.get("cards") or [])[a["index"]]
        return f"buys and uses {item_name(c['center'], c.get('key'))} (${int(c['cost'])})"
    if t == A_REROLL:
        return f"rerolls the shop (${int(es.get('reroll_cost', 0))})"
    if t == A_OPEN_PACK:
        p = (shop.get("packs") or [])[a["index"]]
        return f"buys and opens {item_name(p['key'])} (${int(p['cost'])})"
    if t == A_PICK:
        it = pk[a["index"]] if a["index"] < len(pk) else {}
        tg = a.get("targets") or []
        return (f"takes {item_name(it.get('center', '?'), it.get('key'))}{stickers_of(it)} from the pack"
                + (f" on {cards(tg)}" if tg else ""))
    if t == A_SKIP_PACK:
        return "skips the rest of the pack"
    if t == A_CASH_OUT:
        return "cashes out"
    if t == A_END_SHOP:
        return "leaves the shop"
    if t == A_REROLL_BOSS:
        return "rerolls the boss blind ($10)"
    if t == A_REACH:
        return "reaches for a held card outside the 10-card window (no game action)"
    return f"{ACTION_NAMES[t] if t < len(ACTION_NAMES) else t} {a}"


def execute(a: dict, es_pre: dict, ls: Lockstep, live: bool, log) -> tuple[dict | None, list[str]]:
    """Run one REAL-position action on the real game (live) and the lockstep
    engine. Returns (real gamestate after the move or None, notes). Raises
    StopRun when the real game cannot be driven for this move."""
    t = int(a["type"])
    notes: list[str] = []
    gs = None

    def rr(method, params=None):
        if live:
            return _call_settle(method, params)
        return None

    # --- the env's own pre-move arrangements --------------------------------
    if t == A_PLAY:
        d = ls.call({"cmd": "card_order", "positions": [int(x) for x in a["cards"]]})
        if d.get("hand_perm"):
            notes.append(f"card order: drags the hand to {d['hand_perm']}")
            if live:
                real_rearrange("hand", d["hand_perm"])
    if t in (A_USE, A_PICK) and is_death(a, es_pre):
        d = ls.call({"cmd": "death_targets", "targets": [int(x) for x in a["targets"]]})
        if d.get("hand_perm"):
            notes.append("Death: drags the copied card to the right")
            if live:
                real_rearrange("hand", d["hand_perm"])

    # --- the move itself ------------------------------------------------------
    if t in (A_USE, A_PICK) and is_aura_blind_miss(a, es_pre):
        notes.append("Aura on a face-down card that already has an edition: the game refuses, nothing happens")
        es = ls.call({"cmd": "noop"})
    elif t == A_SELECT:
        rr("select")
        es = ls.call({"cmd": "select_blind"})
    elif t == A_SKIP:
        rr("skip")
        if live:
            time.sleep(4.0)   # W2: skip-tag effects settle
        es = ls.call({"cmd": "skip_blind"})
    elif t == A_PLAY:
        rr("play", {"cards": [int(x) for x in a["cards"]]})
        es = ls.call({"cmd": "play", "positions": [int(x) for x in a["cards"]]})
    elif t == A_DISCARD:
        rr("discard", {"cards": [int(x) for x in a["cards"]]})
        es = ls.call({"cmd": "discard", "positions": [int(x) for x in a["cards"]]})
    elif t == A_SELL_J:
        rr("sell", {"joker": int(a["index"])})
        es = ls.call({"cmd": "sell_joker", "index": int(a["index"])})
    elif t == A_SELL_C:
        rr("sell", {"consumable": int(a["index"])})
        es = ls.call({"cmd": "sell_consumable", "index": int(a["index"])})
    elif t == A_USE:
        p = {"consumable": int(a["index"])}
        if a.get("targets"):
            p["cards"] = [int(x) for x in a["targets"]]
        rr("use", p)
        es = ls.call({"cmd": "use_consumable", "index": int(a["index"]),
                      "targets": [int(x) for x in a.get("targets") or []]})
    elif t == A_MOVE_J:
        n = len(es_pre.get("jokers") or [])
        perm = list(range(n))
        perm.insert(int(a["to"]), perm.pop(int(a["index"])))
        if live:
            real_rearrange("jokers", perm)
        es = ls.call({"cmd": "move_joker", "from": int(a["index"]), "to": int(a["to"])})
    elif t == A_BUY:
        kind, k = buy_target(int(a["index"]), es_pre)
        if kind == "voucher":
            rr("buy", {"voucher": k})
            es = ls.call({"cmd": "buy_voucher_at", "index": k})
        else:
            rr("buy", {"card": k})
            cmd = {"joker": "buy_joker", "cons": "buy_consumable", "pcard": "buy_playing_card"}[kind]
            es = ls.call({"cmd": cmd, "index": k})
    elif t == A_BUY_USE:
        rr("buy_and_use", {"card": int(a["index"])})
        if live:
            time.sleep(0.3)
        es = ls.call({"cmd": "buy_and_use_consumable", "index": int(a["index"])})
    elif t == A_REROLL:
        rr("reroll")
        es = ls.call({"cmd": "reroll"})
    elif t == A_OPEN_PACK:
        rr("buy", {"pack": int(a["index"])})
        es = ls.call({"cmd": "buy_pack", "index": int(a["index"])})
    elif t == A_PICK:
        p = {"card": int(a["index"])}
        if a.get("targets"):
            p["targets"] = [int(x) for x in a["targets"]]
        rr("pack", p)
        es = ls.call({"cmd": "pack_pick", "index": int(a["index"]),
                      "targets": [int(x) for x in a.get("targets") or []]})
    elif t == A_SKIP_PACK:
        rr("pack", {"skip": True})
        es = ls.call({"cmd": "pack_skip"})
    elif t == A_CASH_OUT:
        if live:
            time.sleep(2.5)   # W1: balatrobot cash_out race
        rr("cash_out")
        es = ls.call({"cmd": "cash_out"})
    elif t == A_END_SHOP:
        rr("next_round")
        es = ls.call({"cmd": "end_shop"})
    elif t == A_REROLL_BOSS:
        rr("reroll_boss")
        es = ls.call({"cmd": "reroll_boss"})
    elif t == A_REACH:
        es = ls.call({"cmd": "noop"})
    else:
        raise StopRun(f"action type {t} has no mapping: {a}")

    # --- the env's joker-order macro after the move ---------------------------
    jp = es.get("joker_perm")
    if jp:
        names = [item_name(j["key"]) for j in es["jokers"]]
        notes.append("joker order -> " + ", ".join(names))
        if live:
            real_rearrange("jokers", jp)
    if live:
        gs = settle_gamestate() if t == A_CASH_OUT else rc.rpc("gamestate")
    return gs, notes


# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------


def _norm_key(ch):
    return "q" if ch in ("\x03", "\x04") else ch


def read_key_nowait():
    try:
        import msvcrt
    except ImportError:
        return None
    try:
        if not msvcrt.kbhit():
            return None
        return _norm_key(msvcrt.getwch())
    except Exception:  # noqa: BLE001
        return None


def wait_key(interactive: bool) -> str:
    """SPACE -> 'step', 'a' -> 'auto', 'q' -> 'quit'."""
    if not interactive:
        return "quit"
    import ctypes
    import msvcrt
    user32 = ctypes.windll.user32

    def game_focused() -> bool:
        # SPACE also counts while the GAME window is in front (that is where one looks), read from
        # the keyboard state; A and Q stay keys of this terminal only.
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(user32.GetForegroundWindow(), buf, 256)
        return "balatro" in buf.value.lower()

    was_down = bool(user32.GetAsyncKeyState(0x20) & 0x8000)
    while True:
        if msvcrt.kbhit():
            k = _norm_key(msvcrt.getwch())
            if k == " ":
                return "step"
            if k in ("a", "A"):
                return "auto"
            if k in ("q", "Q"):
                return "quit"
        down = bool(user32.GetAsyncKeyState(0x20) & 0x8000)
        if down and not was_down and game_focused():
            return "step"
        was_down = down
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def free_mem_gb() -> float:
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def launch_game(gamespeed: int, mute: bool = False) -> bool:
    """Start the game with the balatrobot server unless it already answers;
    wait for its health endpoint."""
    import shutil
    import subprocess
    if rc.server_up():
        print("The game is already serving: using it.")
        return True
    free = free_mem_gb()
    if free < 2.0:
        print(f"Only {free:.1f} GB of memory free: not starting the game (needs 2 GB).")
        return False
    uvx = shutil.which("uvx") or str(Path.home() / "miniconda3" / "Scripts" / "uvx.exe")
    print(f"Starting Balatro with the balatrobot mod (gamespeed {gamespeed}); the game window opens ...",
          flush=True)
    # `serve` stays alive as the game's parent (the July note that it exits is no
    # longer true): start it detached so the watcher neither waits on it nor
    # takes the game down when it ends.
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([uvx, "balatrobot@1.5.2", "serve", "--gamespeed", str(gamespeed), *(["--no-audio"] if mute else []),
                      "--logs-path", str(ROOT / "harness" / "logs")],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True)
    for _ in range(90):
        time.sleep(2)
        if rc.server_up():
            print("Game ready.", flush=True)
            time.sleep(2)
            return True
    print("The game did not answer within 3 minutes (is Steam running?).")
    return False


def run(args) -> int:
    torch.set_num_threads(max(1, min(3, args.threads)))
    live = not args.dry_run
    if live and args.launch and not launch_game(args.gamespeed, args.mute):
        return 2
    interactive = live and sys.stdin.isatty() and not args.auto_only
    deck_key = "b_" + args.deck.lower()
    stake_n = STAKES.index(args.stake.upper()) + 1

    pol = load_policy(args.ckpt, torch.device("cpu"))
    pol.eval()
    extra = eval_env_extra("", pol) or {}
    cfg = {"stake": stake_n, "deck": args.deck.lower(), **extra}

    if args.unlock == "profile":
        try:
            mode, unlocked, discovered, note = profile_unlock_mode(cfg)
        except StopRun as e:
            print(f"cannot start: {e}")
            return 2
    else:
        mode, unlocked, discovered, note = args.unlock, [], [], f"unlock mode {args.unlock} (forced)"
        if args.unlock == "full":
            raise SystemExit("--unlock full: pass the profile instead (use --unlock profile)")
    cfg["unlock_mode"] = mode

    brain = Brain(pol, cfg, args.seed, amp=not args.no_amp)
    ls = Lockstep(args.seed, stake_n, deck_key, unlocked, discovered, bool(cfg.get("auto_order")))
    log_dir = ROOT / "harness" / "logs" / "watch"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.seed}_{args.stake.lower()}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    logf = open(log_path, "w", encoding="utf-8")

    def log(rec):
        logf.write(json.dumps(rec, default=str) + "\n")
        logf.flush()

    gs = None
    if live:
        if not rc.server_up():
            print(f"balatrobot is not answering at {rc.URL}: start the game first (harness\\watch_gold.bat does).")
            ls.close()
            return 2
        g0 = rc.rpc("gamestate")
        if g0.get("state") != "MENU":
            rc.rpc("menu")
            time.sleep(1.0)
        rc.rpc("start", {"deck": args.deck.upper(), "stake": args.stake.upper(), "seed": args.seed})
        gs = rc.rpc("gamestate")
        d0 = diff_real(gs, ls.es)
        if d0:
            print(f"[start] real-vs-engine differences at the start: {d0[:6]}")
        log({"move": 0, "start_diffs": d0})

    print()
    print(f"Seed {args.seed} | {args.stake.title()} stake | {args.deck.title()} deck | net {Path(args.ckpt).name} "
          f"(CPU) | {note} -> env unlock mode '{mode}'"
          + ("" if live else " | DRY RUN (engines only)"))
    if live:
        print("Keys: SPACE = play the next move (in this window or with the game window in front).  A = autoplay on/off.  Q = quit.")
        print("Each line: [ante | blind or screen | money | hands/discards left] then the move.")
        print("The game window shows the move; lines marked !! are differences between the game and the engine.")
    print(flush=True)

    autoplay = (not live) or args.auto or args.auto_only
    n = 0
    drifts = 0
    outcome = "stopped at the move limit"
    t_start = time.time()
    try:
        while not brain.env.done and n < args.max_steps:
            es = ls.es
            info = brain.env.info()
            # brain vs lockstep scalars
            bs = (norm_state(info["state"]), float(info["dollars"]), float(info["chips"]),
                  int(info["hands_left"]), int(info["discards_left"]), int(info["ante"]))
            lst = (norm_state(es["state"]), float(es["dollars"]), float(es["chips"]),
                   int(es["hands_left"]), int(es["discards_left"]), int(es["ante"]))
            if bs != lst:
                print(f"    !! brain vs lockstep engine differ: brain={bs} lockstep={lst}")
                log({"move": n, "brain_lockstep_diff": [bs, lst]})
                drifts += 1
            ids_b = brain.joker_ids()
            ids_l = [be.catalog_id(j["key"]) for j in es["jokers"]][:len(ids_b)]
            if ids_b != ids_l:
                print(f"    !! joker row differs: brain={ids_b} lockstep={ids_l}")
                log({"move": n, "joker_row_diff": [ids_b, ids_l]})
                drifts += 1

            ip, a_win, fb = brain.choose()
            a_real = dict(brain.env.to_real_action(a_win))
            t = int(a_real["type"])

            head = (f"#{n + 1:<3} [ante {es['ante']} | {blind_line(es)} | ${int(es['dollars'])}"
                    + (f" | h{es['hands_left']} d{es['discards_left']}"
                       if norm_state(es["state"]) == "SELECTING_HAND" else "") + "]")
            line = f"{head} {describe(a_real, es)}" + ("  (fallback: the env's first legal move)" if fb else "")

            # ---- wait for the human ----
            if live:
                if autoplay:
                    k = read_key_nowait()
                    if k in ("q", "Q"):
                        outcome = "quit"
                        break
                    if k in ("a", "A") and not args.auto_only:
                        autoplay = False
                        print("    [autoplay off]")
                    elif args.autoplay_delay:
                        time.sleep(args.autoplay_delay)
                if not autoplay:
                    print(line + "   [SPACE]", flush=True)
                    c = wait_key(interactive)
                    if c == "quit":
                        outcome = "quit"
                        break
                    if c == "auto":
                        autoplay = True
                        print("    [autoplay on]")
                else:
                    print(line, flush=True)
            else:
                print(line, flush=True)

            # ---- execute on the real game + lockstep, then step the brain ----
            es_pre = es
            try:
                gs, notes = execute(a_real, es_pre, ls, live, log)
            except StopRun as e:
                print(f"    !! {e}")
                outcome = f"stopped: {e}"
                break
            except Exception as e:  # noqa: BLE001
                print(f"    !! the game refused the move: {e}")
                log({"move": n + 1, "action": a_real, "real_error": str(e)})
                outcome = f"real game refused move {n + 1}: {e}"
                break
            obs, r, term, trunc, mask, sinfo = brain.step(ip, a_win)
            n += 1
            for s in notes:
                print(f"      ({s})")
            lp = sinfo.get("last_play")
            if lp:
                bc = sinfo.get("blind_chips") or 0
                print(f"      = {lp['hand']}: {int(lp['chips']):,} x {lp['mult']:g} = {int(lp['score']):,}"
                      f"  -> {int(sinfo['chips']):,}/{int(bc):,}"
                      + (f"  (+${int(lp['dollars'])})" if lp.get("dollars") else ""), flush=True)
            elif t in (A_CASH_OUT,):
                print(f"      = ${int(sinfo['dollars'])} after cash-out")

            mm = [] if brain.env.done else brain.mirror_diff()   # the vec lane auto-resets at the end
            if mm:
                print(f"    !! brain mirror: vec env and single env observations differ in {mm}")
                drifts += 1
            rec = {"move": n, "action": a_real, "window_action": a_win, "fallback": fb, "notes": notes,
                   "value": brain.last_value, "state": ls.es["state"], "dollars": ls.es["dollars"],
                   "ante": ls.es["ante"], "mirror_diff": mm}

            if live and gs is not None:
                diffs = diff_real(gs, ls.es)
                if diffs:
                    # The game's own events (ease_dollars, ease_discard, the chip tween) land a moment after the RPC
                    # answers: read once more before calling anything a difference (VL18P82N move 21: the sale of a
                    # Drunkard answered with the old discard count for ~0.1 s, 29.28).
                    gs = settle_gamestate()
                    diffs = diff_real(gs, ls.es)
                structural, chips_rb = classify_diffs(diffs)
                rec["diffs"] = structural
                rec["chips_readback"] = chips_rb
                if structural:
                    drifts += 1
                    print("    !! game and engine differ after this move: " + "; ".join(structural[:6]),
                          flush=True)
                    if not args.keep_going and autoplay:
                        autoplay = False
                        print("    [autoplay off: a difference was found]")
            log(rec)

        info = brain.env.info()
        if brain.env.done:
            outcome = "WON" if info.get("won") else "lost"
        print(f"\n=== {outcome}: seed {args.seed}, {args.stake.title()} stake, ante {info.get('ante')}, "
              f"{n} moves, {drifts} lockstep differences, {brain.fallbacks} fallback moves, "
              f"{time.time() - t_start:.0f}s ===")
        print(f"log: {log_path}")
        log({"end": outcome, "ante": info.get("ante"), "won": info.get("won"), "moves": n, "drifts": drifts})
    finally:
        ls.close()
        logf.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", default="random", help="run seed (8 chars), or 'random'")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--stake", default="GOLD", choices=STAKES + [s.lower() for s in STAKES])
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--unlock", default="profile", choices=["profile", "fresh"],
                    help="profile = read the active game profile (must be fresh or fully unlocked)")
    ap.add_argument("--dry-run", action="store_true", help="engines only, no game")
    ap.add_argument("--launch", action="store_true",
                    help="start the game (balatrobot serve) unless it already answers, wait for it")
    ap.add_argument("--gamespeed", type=int, default=4, help="game speed when --launch starts it")
    ap.add_argument("--mute", action="store_true", help="start the game without sound")
    ap.add_argument("--auto", action="store_true", help="start in autoplay (A toggles)")
    ap.add_argument("--auto-only", action="store_true",
                    help="unattended autoplay without reading the keyboard (testing from a non-console shell)")
    ap.add_argument("--keep-going", action="store_true", help="do not pause autoplay on a difference")
    ap.add_argument("--autoplay-delay", type=float, default=0.6)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3, help="torch threads (at most 3)")
    ap.add_argument("--no-amp", action="store_true", help="fp32 instead of evalkit's bf16 autocast")
    args = ap.parse_args()
    if args.seed.lower() in ("random", "rand", "?"):
        import random
        import string
        args.seed = "".join(random.choice(string.ascii_uppercase + string.digits) for _ in range(8))
    args.seed = args.seed.upper()
    args.stake = args.stake.upper()
    if not Path(args.ckpt).exists():
        print(f"checkpoint not found: {args.ckpt}", file=sys.stderr)
        return 2
    if not rc.REPLAY_CLI.exists():
        print(f"replay_cli not built: {rc.REPLAY_CLI}\n  cd engine && cargo build --release --example replay_cli",
              file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
