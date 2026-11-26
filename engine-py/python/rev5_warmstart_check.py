"""Forward-identity check of a revision-4 checkpoint loaded into the revision-5 net
(the development log sections 19.3 and 24).

Two vec envs on the SAME seeds are stepped in lockstep with the revision-4 net's actions:
the revision-4 env (`obs_version` 4) and the revision-5 env with the two card keys switched off
(`auto_card_order` / `ordered_targets` false; with them on the exact `sub_play` rows the net
reads change on purpose, which is a behaviour change of the env, not of the net). The unlock
profile is `fresh`, where the revision-5 content (tier-2 vouchers, gated tags, boss reroll) cannot
appear, so the two games are the same game. For every state both nets are evaluated on their own
observation and compared (the revision-4 net's sampled action and its greedy action):

  * `same_shared`: the states where the revision-5 observation equals the revision-4 one in every
    column the revision-4 net reads (obs_f outside g_r5 / tok_r5 / x5, obs_i outside x5_id, the masks except the
    new action-type entries and the x5 mask). On those the claim is exact identity.
  * the other states differ in a column the old net reads (the next boss and tags shown in the
    post-boss shop, a shop To Do hand, the Psychic mask, ...): the distance is measured, not claimed.

    python rev5_warmstart_check.py --ckpt <model.pt> --device cpu --n-envs 32 --steps 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
import evalkit  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402

ACT_KEYS = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")
R5_ARRAYS = ("g_r5", "tok_r5", "x5", "x5_id")


def _shared_columns(spec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boolean column masks (obs_f, obs_i, mask_b, mask_i) of what a revision-4 net reads."""
    f, oi, mb, mi = (spec["PACKED"][k] for k in ("obs_f", "obs_i", "mask_b", "mask_i"))
    n_o = max(v["offset"] + v["len"] for v in oi.values())
    keep_o = np.ones(n_o, bool)
    keep_o[oi["x5_id"]["offset"]:oi["x5_id"]["offset"] + oi["x5_id"]["len"]] = False
    n_f = max(v["offset"] + v["len"] for v in f.values())
    n_b = max(v["offset"] + v["len"] for v in mb.values())
    n_i = max(v["offset"] + v["len"] for v in mi.values())
    keep_f, keep_b, keep_i = np.ones(n_f, bool), np.ones(n_b, bool), np.ones(n_i, bool)
    for k in R5_ARRAYS:
        if k in f:
            keep_f[f[k]["offset"]:f[k]["offset"] + f[k]["len"]] = False
    if "mask_x5" in mb:
        keep_b[mb["mask_x5"]["offset"]:mb["mask_x5"]["offset"] + mb["mask_x5"]["len"]] = False
    t = mb["action_type_mask"]["offset"]
    keep_b[t + 17:t + mb["action_type_mask"]["len"]] = False          # reroll_boss, reach
    return keep_f, keep_o, keep_b, keep_i


def _field_ranges(spec) -> dict:
    """{array: [(start, stop, field)]} of the packed layout, for naming what differs."""
    return {nm: sorted((v["offset"], v["offset"] + v["len"], k) for k, v in spec["PACKED"][nm].items()
                       if isinstance(v, dict) and "offset" in v) for nm in ("obs_f", "obs_i", "mask_b", "mask_i")}


def _differing_fields(b4, b5, i, keeps, ranges) -> set:
    """Names of the fields (outside the revision-5 additions) whose columns differ in row i."""
    out = set()
    for nm, keep in keeps.items():
        d = np.nonzero((b4[nm][i] != b5[nm][i]) & keep)[0]
        for a, b, k in ranges[nm]:
            if ((d >= a) & (d < b)).any():
                out.add(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unlock", default="fresh")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    p4 = evalkit.load_policy(a.ckpt, dev).eval()
    p5 = evalkit.load_policy(a.ckpt, dev, 5).eval()
    assert p5.obs_r5 and not p4.obs_r5
    n_new = sum(1 for k, v in p5.state_dict().items() if k.startswith("r5_") and v.abs().sum() > 0)
    print(f"r4 net {sum(p.numel() for p in p4.parameters()):,} params, r5 net "
          f"{sum(p.numel() for p in p5.parameters()):,}; non-zero r5_ tensors at load: {n_new}", flush=True)

    base = {"unlock_mode": a.unlock, "stake": 1, "auto_order": True}
    v4 = be.BalatroVecEnv(a.n_envs, dict(base, obs_version=4), threads=a.threads)
    v5 = be.BalatroVecEnv(a.n_envs, dict(base, obs_version=5, auto_card_order=False, ordered_targets=False),
                          threads=a.threads)
    b4, b5 = v4.buffers(), v5.buffers()
    seeds = [f"WS{a.seed}{i:05d}" for i in range(a.n_envs)]
    v4.reset_arrays(seeds)
    v5.reset_arrays(seeds)
    keep_f, keep_o, keep_b, keep_i = _shared_columns(be.env_spec())
    keeps = {"obs_f": keep_f, "obs_i": keep_o, "mask_b": keep_b, "mask_i": keep_i}
    ranges = _field_ranges(be.env_spec())
    causes: dict = {}       # frozenset of differing fields -> [count, sum |dlogp|, max |dlogp|, greedy differs]

    def view(b):
        o = P.obs_dict(torch.from_numpy(b["obs_f"].copy()), torch.from_numpy(b["obs_i"].copy()))
        m = P.mask_dict(torch.from_numpy(b["mask_b"].copy()), torch.from_numpy(b["mask_i"].copy()))
        return o, m

    tot = dict(states=0, same_shared=0, lp_greedy_max=0.0, lp_sample_max=0.0, ent_max=0.0, val_max=0.0,
               act_diff=0, shared_act_diff=0, lp_sample_max_other=0.0, diverged=0, reroll=0, reach=0)
    rel_other = []
    for step in range(a.steps):
        o4, m4 = view(b4)
        o5, m5 = view(b5)
        same = np.array([
            np.array_equal(b4["obs_f"][i][keep_f], b5["obs_f"][i][keep_f])
            and np.array_equal(b4["obs_i"][i][keep_o], b5["obs_i"][i][keep_o])
            and np.array_equal(b4["mask_b"][i][keep_b], b5["mask_b"][i][keep_b])
            and np.array_equal(b4["mask_i"][i][keep_i], b5["mask_i"][i][keep_i])
            for i in range(a.n_envs)])
        with torch.no_grad():
            s4 = p4.act(o4, m4, greedy=False)
            g4 = p4.act(o4, m4, greedy=True)
            g5 = p5.act(o5, m5, greedy=True)
            acts_s = {k: s4[k] for k in ACT_KEYS}
            acts_g = {k: g4[k] for k in ACT_KEYS}
            es4, es5 = p4.evaluate(o4, m4, acts_s), p5.evaluate(o5, m5, acts_s)
            eg4, eg5 = p4.evaluate(o4, m4, acts_g), p5.evaluate(o5, m5, acts_g)
        d_s = (es4["logp"] - es5["logp"]).abs().numpy()
        d_g = (eg4["logp"] - eg5["logp"]).abs().numpy()
        d_e = (es4["entropy"] - es5["entropy"]).abs().numpy()
        d_v = (es4["value"] - es5["value"]).abs().numpy()
        differ = np.zeros(a.n_envs, bool)
        for k in ("a_type", "a_sub", "a_ptr", "a_ntgt"):
            differ |= (g4[k] != g5[k]).reshape(a.n_envs, -1).any(1).numpy()
        tot["states"] += a.n_envs
        tot["same_shared"] += int(same.sum())
        tot["act_diff"] += int(differ.sum())
        tot["shared_act_diff"] += int((differ & same).sum())
        for nm, d in (("lp_sample_max", d_s), ("lp_greedy_max", d_g), ("ent_max", d_e), ("val_max", d_v)):
            if same.any():
                tot[nm] = max(tot[nm], float(d[same].max()))
        for i in np.nonzero(~same)[0]:
            key = tuple(sorted(_differing_fields(b4, b5, i, keeps, ranges)))
            c = causes.setdefault(key, [0, 0.0, 0.0, 0])
            c[0] += 1
            c[1] += float(d_s[i])
            c[2] = max(c[2], float(d_s[i]))
            c[3] += int(differ[i])
        if (~same).any():
            tot["lp_sample_max_other"] = max(tot["lp_sample_max_other"], float(d_s[~same].max()))
            rel_other.extend(d_s[~same].tolist())
        # lockstep: the revision-4 net's sampled action drives both envs
        ip = [np.ascontiguousarray(x.numpy()) for x in (
            s4["a_type"], s4["a_sub"], s4["a_ptr"], s4["a_tgt"], s4["a_ntgt"])]
        v4.step_arrays(*ip)
        v5.step_arrays(*ip)
        if not np.array_equal(b4["reward"], b5["reward"]) or not np.array_equal(b4["terminated"], b5["terminated"]):
            tot["diverged"] += 1
    r = np.array(rel_other) if rel_other else np.zeros(1)
    print(f"states {tot['states']}, observation equal in every column the r4 net reads: {tot['same_shared']} "
          f"({100 * tot['same_shared'] / tot['states']:.1f}%), lockstep steps with different reward/terminated: {tot['diverged']}")
    print(f"on the equal states: max |dlogp| sampled action {tot['lp_sample_max']:.3g}, greedy action {tot['lp_greedy_max']:.3g}, "
          f"max |dentropy| {tot['ent_max']:.3g}, max |dvalue| {tot['val_max']:.3g}, greedy action differs on "
          f"{tot['shared_act_diff']} states")
    print(f"on the {tot['states'] - tot['same_shared']} other states: greedy action differs on "
          f"{tot['act_diff'] - tot['shared_act_diff']}; |dlogp| of the sampled action: mean {r.mean():.3g}, "
          f"p99 {np.percentile(r, 99):.3g}, max {r.max():.3g}")
    print("the other states by what differs in a column the r4 net reads (fields; count; mean / max |dlogp|; greedy differs):")
    for key, (n, sm, mx, gd) in sorted(causes.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {n:5d}  {sm / n:7.3g} / {mx:7.3g}  {gd:4d}  {', '.join(key)}")
    ok = tot["shared_act_diff"] == 0 and tot["lp_sample_max"] < 1e-3 and tot["lp_greedy_max"] < 1e-3
    print("RESULT:", "forward identity holds on the equal states" if ok else "FORWARD IDENTITY VIOLATED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
