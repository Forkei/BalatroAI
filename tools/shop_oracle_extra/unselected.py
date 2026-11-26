"""Selection-free view of a shop-oracle run: mean paired difference
(alternative first action minus the net's own, same fair world) by kind of
alternative, using all worlds. No selection -> no winner's curse."""
import json, glob, sys
from collections import defaultdict
import numpy as np

run = sys.argv[1]
roots = [json.loads(l) for l in open(f"{run}/roots.jsonl")]
won = defaultdict(dict)            # (root, cand) -> {world: won}
for f in glob.glob(f"{run}/shards/*.jsonl"):
    for l in open(f):
        d = json.loads(l)
        won[(d["r"], d["c"])][d["w"]] = d["won"]

def table(keyf, title, min_n=8):
    by = defaultdict(list)         # key -> list of per-(root,cand) mean diffs
    for r in roots:
        net = [c for c in r["candidates"] if c["is_net"]]
        if not net:
            continue
        nw = won[(r["root"], net[0]["id"])]
        for c in r["candidates"]:
            if c["is_net"]:
                continue
            cw = won[(r["root"], c["id"])]
            ws = sorted(set(nw) & set(cw))
            if not ws:
                continue
            diff = np.mean([cw[w] - nw[w] for w in ws])
            k = keyf(r, c)
            if k is not None:
                by[k].append((r["root"], diff))
    print(f"\n{title}")
    print(f"  {'key':34s} {'n':>5s} {'mean d_win':>10s} {'+/-95%':>8s} {'share>0':>8s} {'best 10%':>9s}")
    for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(v) < min_n:
            continue
        # cluster by root: average within root first
        pr = defaultdict(list)
        for root, d in v:
            pr[root].append(d)
        m = np.array([np.mean(x) for x in pr.values()])
        allv = np.array([d for _, d in v])
        se = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float("nan")
        print(f"  {str(k):34s} {len(v):5d} {m.mean():+10.4f} {1.96*se:8.4f} {np.mean(allv>0):8.2f} {np.quantile(allv,0.9):+9.3f}")

table(lambda r, c: c["kind"], "by kind of the alternative (vs the net's own action)")
table(lambda r, c: f"net {r['net_kind']} -> {c['kind']}", "by (net's action -> alternative)", min_n=15)
table(lambda r, c: c["label"].split()[-1] if c["kind"] == "voucher" else None, "vouchers the net did not take, by voucher", min_n=6)
table(lambda r, c: ("voucher, $>=30" if r["dollars"] >= 30 else "voucher, $<30") if c["kind"] == "voucher" else None, "voucher alternatives by money")
table(lambda r, c: (f"voucher, ante {min(r['ante'],8)}") if c["kind"] == "voucher" else None, "voucher alternatives by ante", min_n=5)
