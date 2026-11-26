"""Endless-depth probe: play the greedy policy in ENDLESS mode (no ante-8
stop) and record how deep it gets (max ante before GameOver). Baseline for the
'go as far as possible' goal."""
import sys, argparse
sys.path.insert(0, "mcts"); sys.path.insert(0, "engine-py/python")
import numpy as np, torch
from common import load_policy, to_torch, OBS_SPECS, MASK_SPECS, actions_to_dicts
import balatro_env as be


def endless_game(pol, dev, seed, max_steps=2000):
    env = be.BalatroEnv({"unlock_mode": "fresh", "endless": True}); env.reset(seed)
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        if len(legal) == 1:
            env.step(legal[0]); steps += 1; continue
        obs, mask = env.obs(), env.masks()
        ot = to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, OBS_SPECS, dev)
        mt = to_torch({k: np.asarray(v)[None] for k, v in mask.items()}, MASK_SPECS, dev)
        out = pol.act(ot, mt, greedy=True)
        d = actions_to_dicts(out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
                             out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
                             out["a_ntgt"].cpu().numpy(),
                             np.asarray(obs["consumables_id"])[None],
                             np.asarray(obs["pack_id"])[None])[0]
        if d is None:
            d = legal[0]
        env.step(d); steps += 1
    f = env.info()
    return {"ante": f.get("final_ante", f.get("ante", 0)),
            "won": bool(f.get("final_won", f.get("won", False))), "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="training/run3/checkpoints/run3_best.pt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--prefix", default="SOLVE")
    a = ap.parse_args()
    dev = torch.device("cpu"); torch.set_num_threads(4)
    pol = load_policy(a.ckpt, dev)
    antes = []
    for i in range(a.n):
        r = endless_game(pol, dev, f"{a.prefix}{i:04d}")
        antes.append(r["ante"])
        print(f"{a.prefix}{i:04d}: reached ante {r['ante']} (won-by-8={r['won']}) steps={r['steps']}", flush=True)
    antes = np.array(antes)
    print(f"\nENDLESS DEPTH (n={a.n}): mean ante {antes.mean():.2f}  max {int(antes.max())}  "
          f">=9 (won): {int((antes>=9).sum())}/{a.n}  >=12: {int((antes>=12).sum())}/{a.n}")
    print("ENDLESS_PROBE_DONE")


if __name__ == "__main__":
    main()
