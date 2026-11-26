"""True (cross-half) correlation between a shop alternative's effect on P(win) and its effect on
the reward-from-here, for several progress-reward scales (win bonus fixed at 2.0)."""
import json, glob, sys
from collections import defaultdict
import numpy as np
run = sys.argv[1]
roots = [json.loads(l) for l in open(f"{run}/roots.jsonl")]
rows = defaultdict(dict)
for f in glob.glob(f"{run}/shards/*.jsonl"):
    for l in open(f):
        d = json.loads(l); rows[(d["r"], d["c"])][d["w"]] = (d["won"], d["blinds"])
def cum_for(r):
    seq = []; a = r["ante"]; pos = {"boss": 0, "small": 1, "big": 2}[r["beaten"]]
    for _ in range(40):
        seq.append((0.25 if pos == 2 else 0.15) * a / 8); pos += 1
        if pos == 3: pos = 0; a += 1
    return np.concatenate([[0.0], np.cumsum(seq)])
E = []
for r in roots:
    net = [c for c in r["candidates"] if c["is_net"]]
    if not net: continue
    nw = rows[(r["root"], net[0]["id"])]; cum = cum_for(r)
    for c in r["candidates"]:
        if c["is_net"]: continue
        cw = rows[(r["root"], c["id"])]
        ws = sorted(set(nw) & set(cw))
        if len(ws) < 64: continue
        out = []
        for par in (0, 1):
            W = [w for w in ws if w % 2 == par]
            dw = np.mean([cw[w][0] - nw[w][0] for w in W])
            dp = np.mean([cum[min(cw[w][1], 40)] - cum[min(nw[w][1], 40)] for w in W])
            out += [dw, dp]
        E.append(out)
wA, pA, wB, pB = np.array(E).T
def tc(x1, x2, y1, y2):
    cxy = 0.5 * (np.cov(x1, y2)[0, 1] + np.cov(x2, y1)[0, 1])
    return cxy / np.sqrt(np.cov(x1, x2)[0, 1] * np.cov(y1, y2)[0, 1])
print(f"  win vs progress-only: {tc(wA, wB, pA, pB):+.3f}")
for k in (1.0, 0.5, 1/3, 0.2, 0.1):
    rA = k * pA + 2 * wA; rB = k * pB + 2 * wB
    sd_w = np.sqrt(np.cov(2 * wA, 2 * wB)[0, 1]); sd_p = k * np.sqrt(np.cov(pA, pB)[0, 1])
    print(f"  progress x{k:.2f}: corr(win effect, reward effect) {tc(wA, wB, rA, rB):+.3f}   true SD of the win part {sd_w:.4f}, of the progress part {sd_p:.4f}")
