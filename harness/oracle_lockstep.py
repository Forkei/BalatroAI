"""oracle_lockstep.py -- replay the recorded moves of a real run (a watch_play / export_run log) through the engine AND through the
REAL game's code (the headless LuaJIT oracle, tools/headless_oracle/replay_actions.lua) on a chosen profile, and print the
FIRST state where they differ, field by field.

    python harness/oracle_lockstep.py harness/logs/watch/VL18P82N_gold_20261125_181431.jsonl VL18P82N --profile full
    python harness/oracle_lockstep.py LOG SEED --profile fresh --stake 8 --deck red --keep 3

* LOG: a watch_play.py log (`{"move": n, "action": {...}}` lines; `action` is the real-position action the move sent to the game).
* --profile full|fresh: the profile the oracle starts with AND the unlock lists the engine gets (`full` = the 45 jokers, the 16 tier-2
  vouchers, the 5 discoverable tag centers; the oracle unlocks and discovers EVERY center, blind and tag, which is what the game's
  Unlock All button leaves). --profile fresh: both fresh.
* The engine side is `engine/examples/replay_cli.rs` with the env's own arrangements (card order before a play, the joker-order macro
  after each move), exactly as watch_play.py does; those arrangements are written into the command file the oracle replays, so both
  sides see the same hand and joker orders.

No game window is touched; the oracle needs `luajit` on PATH. Output files (--out DIR, default harness/logs/oracle): CMDS tsv, the
oracle's state lines (jsonl) and the engine's.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "engine-py" / "python"))

import watch_play as wp  # noqa: E402

be = wp.be


def unlock_lists(profile: str, stake: int, deck: str) -> tuple[list, list]:
    if profile == "fresh":
        return [], []
    env = be.BalatroEnv({"stake": stake, "deck": deck, "obs_version": 5, "unlock_mode": "full"})
    env.reset("PROFILE0")
    inf = env.info()
    jok, vou = list(inf["unlock_keys"]), list(inf.get("unlock_voucher_keys") or [])
    return jok + vou, list(inf.get("discovered_tag_centers") or [])


class Recorder(wp.Lockstep):
    """The lockstep engine that also writes what the oracle must replay."""

    def __init__(self, seed, stake, deck_key, unlocked, discovered, auto_order, profile):
        super().__init__(seed, stake, deck_key, unlocked, discovered, auto_order)
        self.rows: list[str] = []
        self.step = 0
        self.rows.append(f"-\tnew_run\t{seed}\t{stake}\t{deck_key}\t{profile}")
        self.engine_states = {0: self.es}
        self.rows.append("0\tnoop")

    def call(self, obj: dict) -> dict:
        d = super().call(obj)
        cmd = obj["cmd"]
        a = lambda xs: ",".join(str(int(x)) for x in xs)  # noqa: E731
        if cmd == "card_order":
            if d.get("hand_perm"):
                self.rows.append(f"-\trearrange_hand\t{a(d['hand_perm'])}")
            return d
        if cmd == "death_targets":
            if d.get("hand_perm"):
                self.rows.append(f"-\trearrange_hand\t{a(d['hand_perm'])}")
            return d
        if cmd == "rearrange_hand":
            self.rows.append(f"-\trearrange_hand\t{a(obj['order'])}")
            return d
        if cmd in ("quit", "state"):
            return d
        self.step += 1
        row = {
            "select_blind": ["select_blind"], "skip_blind": ["skip_blind"],
            "play": ["play", a(obj.get("positions", []))], "discard": ["discard", a(obj.get("positions", []))],
            "cash_out": ["cash_out"], "end_shop": ["end_shop"], "reroll": ["reroll"],
            "buy_joker": ["buy_joker", str(obj.get("index"))], "buy_consumable": ["buy_consumable", str(obj.get("index"))],
            "buy_playing_card": ["buy_playing_card", str(obj.get("index"))],
            "buy_and_use_consumable": ["buy_and_use_consumable", str(obj.get("index"))],
            "sell_joker": ["sell_joker", str(obj.get("index"))], "sell_consumable": ["sell_consumable", str(obj.get("index"))],
            "buy_voucher_at": ["buy_voucher_at", str(obj.get("index"))], "buy_pack": ["buy_pack", str(obj.get("index"))],
            "pack_pick": ["pack_pick", str(obj.get("index")), a(obj.get("targets") or [])],
            "use_consumable": ["use_consumable", str(obj.get("index")), a(obj.get("targets") or [])],
            "pack_skip": ["pack_skip"], "reroll_boss": ["reroll_boss"], "noop": ["noop"],
            "move_joker": ["move_joker", str(obj.get("from")), str(obj.get("to"))],
        }.get(cmd)
        if row is None:
            raise SystemExit(f"no oracle mapping for engine command {cmd}")
        self.rows.append("\t".join([str(self.step)] + row))
        self.engine_states[self.step] = d
        if d.get("joker_perm"):
            self.rows.append(f"+\trearrange_jokers\t{a(d['joker_perm'])}")
        return d


def _pk(key):
    """Booster variant suffix: the first shop's `p_buffoon_normal_<1|2>` pick is a global-RNG draw (harness/README.md), not seed-derived."""
    return key.rsplit("_", 1)[0] if key and key.split("_")[-1].isdigit() else key


def norm_ed(e):
    if e is None:
        return None
    e = str(e).lower()
    return {"holographic": "holo"}.get(e, e)


def cards_n(lst, extra=()):
    out = []
    for c in lst or []:
        out.append({k: (norm_ed(c.get(k)) if k == "edition" else c.get(k)) for k in ("key",) + tuple(extra)})
    return out


def _joker_e(j):
    return {"key": j["key"], "edition": norm_ed(j.get("edition")), "sell": j.get("sell"), "eternal": bool(j.get("eternal")),
            "perishable": j.get("perishable") or None, "rental": bool(j.get("rental")), "debuff": bool(j.get("debuff"))}


def _joker_o(j):
    return {"key": j["center"], "edition": norm_ed(j.get("edition")), "sell": j.get("sell"), "eternal": bool(j.get("eternal")),
            "perishable": j.get("perishable") or None, "rental": bool(j.get("rental")), "debuff": bool(j.get("debuff"))}


def comparable_engine(es: dict) -> dict:
    d = {"state": es["state"], "dollars": es["dollars"], "ante": es["ante"], "chips": es["chips"]}
    if es["state"] == "GAME_OVER":
        d["jokers"] = [_joker_e(j) for j in es["jokers"]]
        return d
    d.update(hands_left=es["hands_left"], discards_left=es["discards_left"], deck_count=es["deck_count"],
             hand_size=es.get("hand_size"))
    d["hand"] = [{"key": c["key"], "edition": norm_ed(c.get("edition")), "debuff": bool(c.get("debuff"))} for c in es["hand"]]
    d["jokers"] = [{"key": j["key"], "edition": norm_ed(j.get("edition")), "sell": j.get("sell"), "eternal": bool(j.get("eternal")),
                    "perishable": j.get("perishable") or None, "rental": bool(j.get("rental")), "debuff": bool(j.get("debuff"))}
                   for j in es["jokers"]]
    d["consumables"] = [{"key": c["key"], "edition": norm_ed(c.get("edition"))} for c in es["consumables"]]
    d["hand_levels"] = {k: {"level": v["level"], "chips": v["chips"], "mult": v["mult"], "played": v["played"]}
                        for k, v in es["hand_levels"].items()}
    d["used_vouchers"] = sorted(es.get("used_vouchers") or [])
    if es["state"] == "SELECTING_HAND" and es.get("blind"):
        d["blind"] = {"chips": es["blind"]["chips"]}
    if es.get("shop") and es["state"] == "SHOP":
        sh = es["shop"]
        d["shop"] = {"cards": [{"key": c["center"] if c["center"] not in (None, "c_base") else c["key"], "edition": norm_ed(c.get("edition")),
                                "cost": c["cost"]} for c in sh["cards"]],
                     "vouchers": [{"key": v["key"], "cost": v["cost"]} for v in sh.get("vouchers") or []],
                     "packs": [{"key": _pk(p["key"]), "cost": p["cost"]} for p in sh["packs"]]}
    return d


def comparable_oracle(o: dict) -> dict:
    d = {"state": o["state"], "dollars": o["dollars"], "ante": o["ante"], "chips": o["chips"]}
    if o["state"] == "GAME_OVER":
        d["jokers"] = [_joker_o(j) for j in o["jokers"]]
        return d
    d.update(hands_left=o["hands_left"], discards_left=o["discards_left"], deck_count=o["deck_count"], hand_size=o["hand_size"])
    d["hand"] = [{"key": c["key"], "edition": norm_ed(c.get("edition")), "debuff": bool(c.get("debuff"))} for c in o["hand"]]
    d["jokers"] = [{"key": j["center"], "edition": norm_ed(j.get("edition")), "sell": j.get("sell"), "eternal": bool(j.get("eternal")),
                    "perishable": j.get("perishable") or None, "rental": bool(j.get("rental")), "debuff": bool(j.get("debuff"))}
                   for j in o["jokers"]]
    d["consumables"] = [{"key": c["center"], "edition": norm_ed(c.get("edition"))} for c in o["consumables"]]
    d["hand_levels"] = o["hand_levels"]
    d["used_vouchers"] = o["used_vouchers"]
    if o["state"] == "SELECTING_HAND" and o.get("blind"):
        d["blind"] = {"chips": o["blind"]["chips"]}
    if o.get("shop"):
        sh = o["shop"]
        d["shop"] = {"cards": [{"key": c["center"] if c["center"] != "c_base" else c["key"], "edition": norm_ed(c.get("edition")),
                                "cost": c["cost"]} for c in sh["cards"]],
                     "vouchers": [{"key": v["center"], "cost": v["cost"]} for v in sh["vouchers"]],
                     "packs": [{"key": _pk(p["center"]), "cost": p["cost"]} for p in sh["packs"]]}
    return d


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: engine={a.get(k, '<missing>')!r} oracle={b.get(k, '<missing>')!r}")
            else:
                out += diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length engine={len(a)} oracle={len(b)} (engine={a!r} oracle={b!r})")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, f"{path}[{i}]")
    else:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a))):
                return out
        elif a == b:
            return out
        out.append(f"{path}: engine={a!r} oracle={b!r}")
    return out


def run(log, seed, profile="full", stake=8, deck="red", keep=3, out=None, auto_order=True, quiet=False):
    """Replay one log; returns {"states": n, "first": first differing step or None, "shown": [...]}"""
    recs = [json.loads(line) for line in open(log, encoding="utf-8") if '"action"' in line and '"move"' in line]
    unlocked, discovered = unlock_lists(profile, stake, deck)
    rec = Recorder(seed, stake, "b_" + deck.lower(), unlocked, discovered, auto_order, profile)
    for r in recs:
        try:
            wp.execute(r["action"], rec.es, rec, False, lambda x: None)
        except Exception as e:  # noqa: BLE001
            if not quiet:
                print(f"engine stopped at move {r['move']}: {e}")
            break
    rec.close()

    out = Path(out or ROOT / "harness" / "logs" / "oracle").resolve()
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{seed}_{profile}"
    cmds = out / f"{stem}.cmds.tsv"
    cmds.write_text(chr(10).join(rec.rows) + chr(10), encoding="utf-8")
    (out / f"{stem}.engine.json").write_text(json.dumps(rec.engine_states, default=str), encoding="utf-8")

    env = dict(os.environ)
    env.setdefault("BALATRO_SRC", str(ROOT / "vendor" / "balatro_src") + os.sep)
    p = subprocess.run(["luajit", str(ROOT / "tools" / "headless_oracle" / "replay_actions.lua"), str(cmds)],
                       cwd=str(ROOT / "tools" / "headless_oracle"), env=env, capture_output=True, text=True, encoding="utf-8")
    (out / f"{stem}.oracle.jsonl").write_text(p.stdout, encoding="utf-8")
    if p.returncode not in (0, 2) and not quiet:
        print(p.stderr[-2000:])
    ostates = {}
    for line in p.stdout.splitlines():
        o = json.loads(line)
        ostates[int(o["step"])] = o
    shown = []
    first = None
    for k in sorted(rec.engine_states):
        if k not in ostates:
            shown.append((k, [f"the oracle has no state (it stopped: {p.stderr[-300:].strip()})"]))
            first = first or k
            break
        o = ostates[k]
        if not o.get("ok", True):
            shown.append((k, [f"the oracle could not execute: {o.get('err')}"]))
            first = first or k
            break
        d = diff(comparable_engine(rec.engine_states[k]), comparable_oracle(o))
        if d:
            first = first or k
            if len(shown) < keep:
                row = [r for r in rec.rows if r.split(chr(9))[0] == str(k)]
                shown.append((k, [f"{row[0].split(chr(9))[1:] if row else ''}"] + [x[:400] for x in d[:12]]))
    return {"states": len(rec.engine_states), "first": first, "shown": shown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("seed")
    ap.add_argument("--profile", default="full", choices=["full", "fresh"])
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--deck", default="red")
    ap.add_argument("--keep", type=int, default=3, help="print this many differing steps (default 3)")
    ap.add_argument("--out", default=str(ROOT / "harness" / "logs" / "oracle"))
    ap.add_argument("--no-auto-order", action="store_true")
    args = ap.parse_args()
    res = run(args.log, args.seed, args.profile, args.stake, args.deck, args.keep, args.out, not args.no_auto_order)
    for k, lines in res["shown"]:
        print(f"--- step {k} {lines[0]}")
        for x in lines[1:]:
            print("   ", x)
    if res["first"] is None:
        print(f"{res['states']} states, engine and oracle agree on every compared field")
    else:
        print(f"first differing step: {res['first']}")


if __name__ == "__main__":
    main()
