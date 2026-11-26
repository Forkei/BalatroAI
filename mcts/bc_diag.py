import sys, os, numpy as np, torch, collections
sys.path.insert(0, "mcts"); sys.path.insert(0, "engine-py/python")
from common import load_policy, OBS_SPECS, MASK_SPECS

z = np.load("scratchpad/gx_corpus.npz")
dev = torch.device("cuda")
obs = {k: torch.as_tensor(np.asarray(z["obs_" + k])).to(dev, dt) for k, dt in OBS_SPECS.items()}
mask = {k: torch.as_tensor(np.asarray(z["mask_" + k])).to(dev, dt) for k, dt in MASK_SPECS.items()}
act = {"a_" + s: torch.as_tensor(z["a_" + s]).to(dev, torch.long) for s in ["type", "sub", "ptr", "tgt", "ntgt"]}
pol = load_policy("training/priors/run9_gold_latest.pt", dev)
with torch.no_grad():
    ev = pol.evaluate(obs, mask, act)
lp = ev["logp"].float().cpu().numpy()
at = z["a_type"]
print("logp: min=%.1f max=%.1f mean=%.2f" % (lp.min(), lp.max(), lp.mean()))
bad = lp < -50
print("n_bad(logp<-50)=%d / %d" % (int(bad.sum()), len(lp)))
print("bad by a_type:", dict(collections.Counter(at[bad].tolist())))
print("all by a_type:", dict(collections.Counter(at.tolist())))
print("median logp(good):", float(np.median(lp[~bad])))
