"""One shard of the MATCHED-SEED god-vs-fair gap eval. Same net, same seeds,
three conditions selectable by --mode:
  god    = perfect_info MCTS (CHEATS; the ceiling)   [n_sim]
  fair   = determinized MCTS (legal; the real agent) [n_sim]
  greedy = net argmax, no search                     (fast)
Establishes the TRUE gap between the fair agent and its own god mode on
identical games — the number the 0.852 goal actually depends on."""
from __future__ import annotations
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine-py", "python"))
import numpy as np, torch
from common import load_policy, to_torch, OBS_SPECS, MASK_SPECS, actions_to_dicts
from search import MCTS
from god_mode import play_god
import balatro_env as be


def play_search(mcts, seed, max_steps=500):
    """Full game with determinized (fair) MCTS — play_god without the perfect_info
    assert. Same loop, so god vs fair differ ONLY in perfect_info."""
    env = be.BalatroEnv(mcts.env_config); env.reset(seed)
    steps = 0
    while not env.done and steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        a = legal[0] if len(legal) == 1 else mcts.run(env.clone_state())[0]
        _, _r, _t, _tr, _m, _info = env.step(a)
        steps += 1
    f = env.info()
    return {"won": bool(f.get("final_won", f.get("won", False))),
            "ante": f.get("final_ante", f.get("ante", 0))}


def greedy_game(pol, dev, seed, env_cfg, max_steps=500):
    env = be.BalatroEnv(env_cfg); env.reset(seed)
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
    return {"won": f.get("final_won", f.get("won", False)),
            "ante": f.get("final_ante", f.get("ante", 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["god", "fair", "greedy"], required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--ckpt", default="training/run3/checkpoints/run3_best.pt")
    ap.add_argument("--n-sim", type=int, default=64)
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--prefix", default="GOD")
    ap.add_argument("--pad", type=int, default=5,
                    help="zero-pad width for seed index (4 matches EVAL_SEEDS SOLVE0000)")
    ap.add_argument("--out", default="scratchpad/gap_out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--unlock", default="fresh")
    a = ap.parse_args()
    env_cfg = {"unlock_mode": a.unlock, "stake": a.stake}
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device); torch.manual_seed(0); torch.set_num_threads(1)
    pol = load_policy(a.ckpt, dev)
    mcts = None
    if a.mode in ("god", "fair"):
        mcts = MCTS(pol, dev, n_sim=a.n_sim, n_samples=a.n_samples,
                    perfect_info=(a.mode == "god"), seed=0, env_config=env_cfg)
    csv = os.path.join(a.out, f"{a.mode}_{a.start}_{a.end}.csv")
    with open(csv, "w") as f:
        for i in range(a.start, a.end):
            seed = f"{a.prefix}{i:0{a.pad}d}"
            try:
                t0 = time.time()
                if a.mode == "greedy":
                    r = greedy_game(pol, dev, seed, env_cfg)
                elif a.mode == "fair":
                    r = play_search(mcts, seed)
                else:
                    r = play_god(mcts, seed)
                f.write(f"{seed},{int(bool(r['won']))},{r['ante']}\n"); f.flush()
                print(f"{a.mode} {seed}: won={int(bool(r['won']))} ante={r['ante']} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
            except Exception:
                print(f"{a.mode} {seed}: ERROR\n{traceback.format_exc()}", flush=True)
    print(f"{a.mode.upper()} SHARD {a.start}-{a.end} DONE", flush=True)


if __name__ == "__main__":
    main()
