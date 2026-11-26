"""replay_record.py -- record one run of the net in the REAL game as a replay (harness/README.md, "Replay viewer").

    python harness/replay_record.py --seed BLK00002 --deck BLACK --stake GOLD --ckpt SP_320M.pt --out replays/BLK00002

The run is played live once (watch_play's loop: the net on the packed one-lane path, the engine in lockstep, the
real game over the balatrobot bridge) at a high game speed. For every move the recorder stores the EXACT bridge calls
that were sent (including the card / joker drags the env does by itself), the move in words, the net's value estimate,
the context before the move and a fingerprint of the game position after it; after every move it also writes a
snapshot of the position with the mod's `save` (the game's own save data), so the viewer can jump to any position.

Output directory: replay.json (schema in harness/README.md) and snaps/sNNNN.jkr.
Needs the game running with the mod (harness/watch_gold.bat or watch_play.launch_game); the active profile must be
fresh or fully unlocked (watch_play.profile_unlock_mode), it is stored in the header and checked by the viewer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))

import torch  # noqa: E402

import replay_lib as RL  # noqa: E402
import watch_play as wp  # noqa: E402
from evalkit import eval_env_extra, load_policy  # noqa: E402

rc = wp.rc
(A_SELECT, A_SKIP, A_PLAY, A_DISCARD, A_SELL_J, A_SELL_C, A_USE, A_MOVE_J, A_BUY, A_BUY_USE,
 A_REROLL, A_OPEN_PACK, A_PICK, A_SKIP_PACK, A_CASH_OUT, A_END_SHOP) = range(16)


def kind_name(t: int, a: dict, es: dict) -> str:
    """The replay file's name of the move (the RPC kind), finer than the env's action type for buys."""
    if t == A_BUY:
        k, _ = wp.buy_target(int(a["index"]), es)
        return {"voucher": "buy_voucher", "joker": "buy_joker", "cons": "buy_consumable", "pcard": "buy_card"}[k]
    return RL.ACTION_KIND.get(t, f"action_{t}")


def current_blind(es: dict):
    for k in ("small", "big", "boss"):
        b = (es.get("blinds") or {}).get(k) or {}
        if b.get("status") in ("CURRENT", "SELECT"):
            return k, b
    return None, None


def event_of(t: int, a: dict, es: dict):
    """Key-moment event of a move, read from the PRE-move lockstep dump."""
    shop = es.get("shop") or {}
    if t == A_SELECT:
        k, b = current_blind(es)
        if b:
            return {"t": "blind_start", "name": b["name"], "req": int(b["score"]), "boss": k == "boss"}
    elif t == A_SKIP:
        k, b = current_blind(es)
        if b:
            return {"t": "skip", "name": b["name"], "tag": b.get("tag")}
    elif t == A_BUY:
        kind, k = wp.buy_target(int(a["index"]), es)
        if kind == "voucher":
            vs = shop.get("vouchers") or []
            v = vs[k] if k < len(vs) else {}
            return {"t": "voucher", "name": wp.item_name(v.get("key", "?")), "cost": int(v.get("cost", 0))}
        c = (shop.get("cards") or [])[k]
        if kind == "joker":
            return {"t": "joker_buy", "src": "shop", "name": wp.item_name(c["center"], c.get("key")),
                    "cost": int(c["cost"]), "edition": c.get("edition")}
    elif t == A_PICK:
        pc = (es.get("pack") or {}).get("cards") or []
        it = pc[a["index"]] if a["index"] < len(pc) else {}
        if str(it.get("center", "")).startswith("j_"):
            return {"t": "joker_buy", "src": "pack", "name": wp.item_name(it["center"], it.get("key")), "cost": 0,
                    "edition": it.get("edition")}
    elif t == A_SELL_J:
        jok = es.get("jokers") or []
        j = jok[a["index"]] if a["index"] < len(jok) else {}
        return {"t": "joker_sell", "name": wp.item_name(j.get("key", "?")), "gain": int(j.get("sell", 0))}
    return None


def refingerprint_unsettled(out: Path, everything: bool = False) -> int:
    """A position whose fingerprint was taken before the game settled (the win screen never reports idle) gets the
    fingerprint of its own snapshot, loaded and settled. Returns how many were fixed."""
    r = RL.load_replay(out)
    n = 0
    dropped = 0
    RL.set_speed(8, uncapped=True)
    for mv in r["moves"]:
        p = RL.snap_path(r, mv["i"]) if (mv.get("unsettled") or everything) else None
        if p:
            try:
                RL.load_snapshot(p)
                f = RL.settle(min_wait=0.5, timeout=15.0)
            except Exception as e:  # noqa: BLE001
                print(f"  move {mv['i']}: loading its snapshot failed ({type(e).__name__}): dropped", flush=True)
                r["snapshots"].pop(str(mv["i"]), None)
                mv["snap_dropped"] = True
                mv.pop("snap", None)
                dropped += 1
                time.sleep(2.0)
                continue
            if everything and not mv.get("unsettled"):
                if f["fp"] != mv.get("fp"):
                    # the game's own save of this position does not reproduce the live position (seen inside a
                    # multi-pick Buffoon pack right after a pick / sale): never seek by it, the viewer then loads the
                    # snapshot before and plays the recorded move forward
                    print(f"  move {mv['i']}: the snapshot does not reproduce the live position: dropped", flush=True)
                    r["snapshots"].pop(str(mv["i"]), None)
                    mv["snap_dropped"] = True
                    mv.pop("snap", None)
                    dropped += 1
                mv["fp_main"] = f.get("main") if f["fp"] == mv.get("fp") else mv.get("fp_main")
            else:
                mv["fp"] = f["fp"]
                mv["fp_main"] = f.get("main")
                mv["fp_note"] = "fingerprint of the loaded snapshot (the live position never reported idle)"
                mv.pop("unsettled", None)
            n += 1
    if n:
        r["header"]["snapshots_dropped"] = sum(1 for m in r["moves"] if m.get("snap_dropped"))
        RL.save_replay(out, r)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--stake", default="GOLD")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--snapshots", default="dense", choices=["dense", "blind", "none"],
                    help="dense = after every move (instant seeking); blind = blind starts and shop entries only")
    ap.add_argument("--gamespeed", type=float, default=8.0, help="game speed while recording")
    ap.add_argument("--max-moves", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--unlock", default="profile", choices=["profile", "fresh"])
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip the check that every snapshot reproduces its live fingerprint")
    ap.add_argument("--refp", action="store_true", help="only re-fingerprint the unsettled positions of an existing replay (--out)")
    ap.add_argument("--refp-all", action="store_true", help="load every snapshot of an existing replay (--out): store the readable fingerprint, report live-vs-snapshot differences")
    args = ap.parse_args()
    if args.refp or args.refp_all:
        print(refingerprint_unsettled(Path(args.out), everything=args.refp_all), "positions re-fingerprinted")
        return 0
    args.seed, args.stake = args.seed.upper(), args.stake.upper()
    out = Path(args.out)
    (out / "snaps").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(3, args.threads)))

    if not RL.server_up():
        print("the game is not serving: start it first (watch_play.launch_game / harness\\watch_gold.bat)")
        return 2
    stake_n = wp.STAKES.index(args.stake) + 1
    pol = load_policy(args.ckpt, torch.device("cpu"))
    pol.eval()
    cfg = {"stake": stake_n, "deck": args.deck.lower(), **(eval_env_extra("", pol) or {})}
    mode, unlocked, discovered, note = wp.profile_unlock_mode(cfg)
    cfg["unlock_mode"] = mode
    prof = RL.rpc("profile", {})
    info_mod = RL.rpc("replay", {"op": "info"})
    brain = wp.Brain(pol, cfg, args.seed, amp=not args.no_amp)
    ls = wp.Lockstep(args.seed, stake_n, "b_" + args.deck.lower(), unlocked, discovered, bool(cfg.get("auto_order")))

    # --- record the bridge calls each move makes ---------------------------------------------------------------
    cur_calls: list = []
    orig_call = wp._call_settle

    def rec_call(method, params=None, tries=6, delay=0.6):
        res = orig_call(method, params, tries, delay)
        cur_calls.append([method, params or {}])
        return res

    wp._call_settle = rec_call

    # --- start the run -------------------------------------------------------------------------------------------
    g0 = RL.rpc("gamestate")
    if g0.get("state") != "MENU":
        RL.rpc("menu")
        time.sleep(1.0)
    RL.rpc("start", {"deck": args.deck, "stake": args.stake, "seed": args.seed})
    RL.set_speed(args.gamespeed, uncapped=args.gamespeed >= 8)
    f0 = RL.settle(min_wait=0.5, timeout=20.0)
    d0 = wp.diff_real(RL.rpc("gamestate"), ls.es)
    print(f"\nrecording {args.seed} {args.stake} {args.deck} on profile slot {prof['profile']} ({note} -> '{mode}'), "
          f"net {Path(args.ckpt).name}, game speed {args.gamespeed:g}; start diffs: {d0[:4]}", flush=True)
    snaps: dict[str, str] = {}

    def snap(k: int) -> str | None:
        p = out / "snaps" / f"s{k:04d}.jkr"
        if RL.save_snapshot(p):
            snaps[str(k)] = f"snaps/s{k:04d}.jkr"
            return snaps[str(k)]
        return None

    if args.snapshots != "none":
        snap(0)

    moves: list[dict] = []
    drifts = 0
    n = 0
    t_start = time.time()
    round_hands_total = None
    while not brain.env.done and n < args.max_moves:
        es = ls.es
        ip, a_win, fb = brain.choose()
        a_real = dict(brain.env.to_real_action(a_win))
        a_real = json.loads(json.dumps(a_real, default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o)))
        t = int(a_real["type"])
        st_pre = wp.norm_state(es["state"])
        bk, bl = current_blind(es)
        in_round = st_pre == "SELECTING_HAND"
        mv = {
            "i": n + 1, "kind": kind_name(t, a_real, es), "action": a_real, "words": wp.describe(a_real, es),
            "value": round(float(brain.last_value), 4), "fallback": fb, "state": st_pre,
            "ante": int(es["ante"]), "money": int(es["dollars"]),
            "blind": (es.get("blind") or {}).get("name") if in_round else None,
            "boss": (bk == "boss") if in_round else False,
            "req": int((es.get("blind") or {}).get("chips", 0)) if in_round else None,
            "score_before": int(es.get("chips", 0)) if in_round else None,
            "hands_left": int(es["hands_left"]) if in_round else None,
            "discards_left": int(es["discards_left"]) if in_round else None,
            "hands_total": round_hands_total if in_round else None,
        }
        ev = event_of(t, a_real, es)
        if ev:
            mv["ev"] = ev
        print(f"#{n + 1:<3} [ante {es['ante']} | {wp.blind_line(es)} | ${int(es['dollars'])}] {mv['words']}"
              + ("  (fallback)" if fb else ""), flush=True)
        cur_calls.clear()
        if t == A_CASH_OUT:
            mv["payout"] = RL.payout_wait(None, 25.0, args.gamespeed)
        es_pre = es
        try:
            gs, notes = wp.execute(a_real, es_pre, ls, True, lambda rec: None)
        except Exception as e:  # noqa: BLE001
            print(f"    !! the game refused the move: {e}")
            return 3
        mv["rpc"] = [list(c) for c in cur_calls]
        obs, r, term, trunc, mask, sinfo = brain.step(ip, a_win)
        n += 1
        if notes:
            mv["notes"] = notes
        lp = sinfo.get("last_play")
        if lp:
            mv["play"] = {"hand": lp["hand"], "chips": int(lp["chips"]), "mult": float(lp["mult"]),
                          "score": int(lp["score"])}
            mv["result"] = f"{lp['hand']}: {int(lp['chips']):,} x {lp['mult']:g} = {int(lp['score']):,}"
            print(f"      = {mv['result']} -> {int(sinfo['chips']):,}/{int(sinfo.get('blind_chips') or 0):,}")
        st_after = wp.norm_state(ls.es["state"])
        mv["state_after"] = st_after
        mv["ante_after"] = int(ls.es["ante"])
        mv["money_after"] = int(ls.es["dollars"])
        if lp:
            mv["score_after"] = int(sinfo["chips"])
            mv["cleared"] = st_after in ("ROUND_EVAL",) or (brain.env.done and bool(sinfo.get("won")))
        if t == A_SELECT:
            round_hands_total = int(ls.es["hands_left"])
        # --- real vs engine ----------------------------------------------------------------------------------
        if gs is not None:
            diffs = wp.diff_real(gs, ls.es)
            if diffs:
                gs = wp.settle_gamestate()
                diffs = wp.diff_real(gs, ls.es)
            structural, _ = wp.classify_diffs(diffs)
            if structural:
                drifts += 1
                mv["diffs"] = structural[:6]
                print("    !! game and engine differ: " + "; ".join(structural[:4]), flush=True)
        # --- fingerprint and snapshot ------------------------------------------------------------------------
        f = RL.settle(min_wait=0.3, timeout=20.0)
        mv["fp"] = f.get("fp")
        mv["fp_main"] = f.get("main")
        mv["fp_state"] = f.get("state")
        if f.get("unsettled"):
            mv["unsettled"] = True
        if args.snapshots == "dense" or (args.snapshots == "blind" and (t == A_SELECT or st_after == "SHOP")):
            if f.get("state") in RL.SAVABLE:
                s = snap(n)
                if s:
                    mv["snap"] = s
        moves.append(mv)
        if n % 25 == 0:
            print(f"    ... {n} moves, {time.time() - t_start:.0f}s", flush=True)

    info = brain.env.info()
    won = bool(info.get("won")) if brain.env.done else None
    outcome = "WON" if won else ("lost" if brain.env.done else "stopped")
    header = {
        "seed": args.seed, "deck": args.deck, "stake": args.stake,
        "profile": {"slot": prof["profile"], "unlock_mode": mode, "note": note,
                    "jokers_unlocked": prof.get("jokers_unlocked"), "jokers_total": prof.get("jokers_total")},
        "fingerprint": {"version": f0.get("fp_version"),
                        "covers": "state, ante, round, money, score, hands / discards, blind, jokers (order, edition, stickers, "
                                  "sell value, counters), consumables (order), hand cards (ORDER, highlighted), deck size, used "
                                  "vouchers, shop / pack contents (order, highlighted), the pseudorandom table"},
        "game": {"balatro": "1.0.1o", "steamodded": "1.0.0~BETA-1814a", "balatrobot": "1.5.2",
                 "replay_mod": info_mod.get("version")},
        "player": {"kind": "net", "ckpt": Path(args.ckpt).name,
                   "description": "this project's reinforcement-learned net, greedy, CPU; moves are what the net chose, "
                                  "the value is its value head (not a probability, about 1 = expects to win)"},
        "result": {"outcome": outcome, "moves": n, "ante": int(info.get("ante") or 0), "lockstep_diffs": drifts,
                   "fallback_moves": brain.fallbacks},
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "record_gamespeed": args.gamespeed,
        "snapshot_mode": args.snapshots,
    }
    replay = {"schema": RL.SCHEMA, "header": header, "start": {"fp": f0.get("fp"), "state": f0.get("state")},
              "moves": moves, "snapshots": snaps}
    replay["moments"] = RL.compute_moments(moves, header)
    replay["ante_bands"] = RL.ante_bands(moves)
    RL.save_replay(out, replay)
    ls.close()
    if args.snapshots != "none" and not args.no_verify:
        print("verifying every snapshot against its live fingerprint (loads each one) ...", flush=True)
        nfix = refingerprint_unsettled(out, everything=True)
        print(f"{nfix} snapshots checked")
    print(f"\n=== {outcome}: {n} moves, {drifts} lockstep differences, {len(snaps)} snapshots, "
          f"{len(replay['moments'])} key moments, {time.time() - t_start:.0f}s -> {out / 'replay.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
