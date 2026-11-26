"""Loss dissection: for a slice of seeds, play the raw policy to the end; for
every seed the policy LOSES, replay it with a readable move-by-move trace AND
play perfect-info god-mode on the same seed with its own trace. Seeds where god
WINS but policy lost are the fixable losses -- the two trajectories side by side
show exactly what god did differently (the mistake). God cheats and is used ONLY
as a diagnostic oracle here; nothing it produces is ever a training target.

Robust-by-design for this box: single process (NO multiprocessing -> no torch
fork deadlock), CPU only. Parallelism is OS-level: launch many slices with `&`.

Run one slice:
  CUDA_VISIBLE_DEVICES="" python loss_dissect.py --start 0 --end 30 \
     --ckpt ../training/run2/checkpoints/best.pt --out /workspace/loss_traces \
     --prefix DISSECT --god-n-sim 32
"""
from __future__ import annotations
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import numpy as np
import torch
from common import load_policy
from search import MCTS
from validate_search import greedy_action
import balatro_env as be

TYPES = ["SELECT_BLIND", "SKIP_BLIND", "PLAY_HAND", "DISCARD", "SELL_JOKER",
         "SELL_CONSUM", "USE_CONSUM", "MOVE_JOKER", "BUY", "BUY_AND_USE",
         "REROLL", "OPEN_PACK", "PICK_PACK", "SKIP_PACK", "CASH_OUT",
         "END_SHOP", "REARRANGE"]

# catalog id -> readable name, if the engine exposes it
try:
    _CAT = be.catalog_names() if hasattr(be, "catalog_names") else {}
    if isinstance(_CAT, list):
        _CAT = {i: n for i, n in enumerate(_CAT)}
except Exception:
    _CAT = {}


def nm(cid):
    try:
        cid = int(cid)
    except Exception:
        return str(cid)
    if cid <= 0:
        return None
    return _CAT.get(cid, f"id{cid}")


def named_list(ids):
    out = []
    for x in np.asarray(ids).ravel().tolist():
        n = nm(x)
        if n:
            out.append(n)
    return out


def fmt_action(a, obs):
    """Human-readable action string, naming the item where we can."""
    t = int(a.get("type", -1))
    label = TYPES[t] if 0 <= t < len(TYPES) else f"TYPE{t}"
    idx = a.get("index")
    tgts = a.get("targets")
    cards = a.get("cards")
    extra = ""
    if t in (8, 9, 10, 11):  # buy / buy+use / reroll / open pack -> shop item
        if idx is not None:
            extra = f" shop[{idx}]={nm(np.asarray(obs['shop_id']).ravel()[idx]) if idx < np.asarray(obs['shop_id']).size else '?'}"
    elif t in (4, 7):  # sell/move joker
        if idx is not None:
            extra = f" joker[{idx}]={nm(np.asarray(obs['jokers_id']).ravel()[idx]) if idx < np.asarray(obs['jokers_id']).size else '?'}"
    elif t in (5, 6):  # sell/use consumable
        if idx is not None:
            extra = f" consum[{idx}]={nm(np.asarray(obs['consumables_id']).ravel()[idx]) if idx < np.asarray(obs['consumables_id']).size else '?'}"
    elif t == 12:  # pick from pack
        if idx is not None:
            extra = f" pack[{idx}]={nm(np.asarray(obs['pack_id']).ravel()[idx]) if idx < np.asarray(obs['pack_id']).size else '?'}"
    if cards is not None:
        extra += f" cards={list(cards)}"
    if tgts is not None:
        extra += f" targets={list(tgts)}"
    return label + extra


def decode_hand(obs):
    """Best-effort human hand: obs['hand'] rows -> rank/suit if decodable, else size."""
    h = np.asarray(obs.get("hand"))
    if h.ndim != 2 or h.shape[0] == 0:
        return "?"
    # count non-zero rows as cards present
    present = int((np.abs(h).sum(axis=1) > 1e-6).sum())
    return f"{present} cards"


def record(agent_step, seed, env_config, label, max_steps=500):
    """Play one game, logging each decision. agent_step(env)->action dict."""
    env = be.BalatroEnv(env_config)
    env.reset(seed)
    log = []
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        obs = env.obs()
        info = env.info()
        a = legal[0] if len(legal) == 1 else agent_step(env)
        jok = named_list(obs["jokers_id"])
        con = named_list(obs["consumables_id"])
        st = info.get("state")
        line = (f"[{steps:3d}] a{info.get('ante')} {st:<12} "
                f"chips={info.get('chips'):.0f}/{info.get('blind_chips')} "
                f"${info.get('dollars'):.0f} h{info.get('hands_left')} "
                f"d{info.get('discards_left')} blind={info.get('blind')} "
                f"| J[{','.join(jok) if jok else '-'}] "
                f"C[{','.join(con) if con else '-'}] hand={decode_hand(obs)} "
                f"=> {fmt_action(a, obs)}")
        log.append(line)
        env.step(a)
        steps += 1
    fin = env.info()
    return log, {"ante": fin.get("final_ante", fin.get("ante")),
                 "won": bool(fin.get("final_won", fin.get("won"))),
                 "blind": fin.get("blind"), "chips": fin.get("chips"),
                 "target": fin.get("blind_chips"), "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--ckpt", default="../training/run2/checkpoints/best.pt")
    ap.add_argument("--out", default="/workspace/loss_traces")
    ap.add_argument("--prefix", default="DISSECT")
    ap.add_argument("--god-n-sim", type=int, default=32)
    ap.add_argument("--unlock-mode", default="fresh")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    pol = load_policy(a.ckpt, dev)
    cfg = {"unlock_mode": a.unlock_mode}
    god = MCTS(pol, dev, n_sim=a.god_n_sim, perfect_info=True, seed=0)

    def pol_step(env):
        return greedy_action(pol, env, dev)

    def god_step(env):
        return god.run(env.clone_state())[0]

    for i in range(a.start, a.end):
        seed = f"{a.prefix}{i:04d}"
        try:
            t0 = time.time()
            plog, pfin = record(pol_step, seed, cfg, "policy")
            if pfin["won"]:
                print(f"{seed}: policy WON (ante {pfin['ante']}) -- skip", flush=True)
                continue
            # policy lost -> get the god counterfactual on the same seed
            glog, gfin = record(god_step, seed, cfg, "god")
            tag = "FIXABLE" if gfin["won"] else "CURSED"
            path = os.path.join(a.out, f"{seed}_{tag}.txt")
            with open(path, "w") as f:
                f.write(f"SEED {seed}   [{tag}]\n")
                f.write(f"POLICY: LOST at ante {pfin['ante']} blind={pfin['blind']} "
                        f"chips={pfin['chips']:.0f}/{pfin['target']} steps={pfin['steps']}\n")
                f.write(f"GOD   : {'WON' if gfin['won'] else 'LOST'} ante {gfin['ante']} "
                        f"steps={gfin['steps']}\n")
                f.write("\n===== POLICY TRAJECTORY (the run that LOST) =====\n")
                f.write("\n".join(plog))
                f.write("\n\n===== GOD TRAJECTORY (perfect-info oracle, same seed) =====\n")
                f.write("\n".join(glog))
                f.write("\n")
            print(f"{seed}: {tag} (policy a{pfin['ante']} vs god a{gfin['ante']} "
                  f"won={gfin['won']}) [{time.time()-t0:.0f}s] -> {path}", flush=True)
        except Exception:
            print(f"{seed}: ERROR\n{traceback.format_exc()}", flush=True)
    print(f"SLICE {a.start}-{a.end} DONE", flush=True)


if __name__ == "__main__":
    main()
