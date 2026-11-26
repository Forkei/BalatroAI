"""Shop-headroom oracle (docs/SHOP_ORACLE.md, docs/HUMANLIKE_PLAN.md decision H2).

At real shop decisions from the net's own games: how much does the outcome of the
run change between the available FIRST actions (the net's own choice, leaving,
buying each shop row, a reroll, opening each pack) when each is played forward
over many FAIR futures with the same net doing everything afterwards?

Three phases, one run directory (each phase resumes / is skipped when done):

  --collect   play the checkpoint greedily on the ORC panel (seeds ORC00000..);
              a ROOT is the first decision of a shop (the state right after
              cash_out) at ante >= --min-ante; one root per game, drawn with a
              fixed seed among the game's eligible shops. Stored in roots.jsonl
              with its context, the net's greedy action and probability, the
              legal shop actions, the candidate first actions (cap --max-cand)
              and the action history that rebuilds the root exactly.
  --rollouts  every job (root, candidate, world): the root is restored into the
              fair world seed(root, world) (shared by all candidates of the root:
              common random numbers), the candidate is played as the first action
              and the same net plays greedily to the end of the run (win at ante
              8, loss, or --step-cap steps). All lanes stay busy through a job
              queue; finished jobs go to shards/ (an interrupted run resumes).
  --analyse   numpy only (no torch): power first, then the split-sample
              replicated gain, change rate, variance components, breakdowns and
              the top roots for a human to read.

Without a phase flag all three run in order. Examples (docs/SHOP_ORACLE.md has
the exact pilot / full commands):

  python shop_oracle.py --run-dir D --ckpt X.pt --roots 100 --worlds 64 --device cuda
  python shop_oracle.py --run-dir D --analyse
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import balatro_env as be  # noqa: E402

SPEC = be.env_spec()
PK = SPEC["PACKED"]
_OF, _OI, _MB = PK["obs_f"], PK["obs_i"], PK["mask_b"]
MAX_TGT = PK["MAX_TGT"]

# action types (spec.rs)
A_SELL_JOKER, A_SELL_CONS, A_USE_CONS, A_MOVE_J = 4, 5, 6, 7
A_BUY, A_BUY_USE, A_REROLL, A_OPEN_PACK, A_CASH_OUT, A_END_SHOP = 8, 9, 10, 11, 14, 15
ST_ROUND_EVAL, ST_SHOP = 2, 3                      # G_STATE one-hot order
SHOP_KINDS = ["joker", "consumable", "playing_card", "voucher", "pack"]
N_SHOP_ROWS_BUY = 7                                # 6 card rows + the voucher row
KIND_OF_BUY = {"joker": "buy_joker", "consumable": "buy_consumable",
               "playing_card": "buy_card", "voucher": "voucher", "pack": "pack"}
CATALOG = list(be.catalog_keys())
PANEL = "ORC"                                      # disjoint from DEV/TST/FIN/SOLVE/ESP/ESH
# Run settings fixed by a run directory's first invocation (config.json).
FIXED = dict(stake=1, unlock="random", env_json='{"obs_version": 4, "auto_order": true}',
             guard_moves=None, min_ante=2, max_cand=8)
SALT_WORLD = 0x5348_4F50_4F52_4143                 # "SHOPORAC"
SALT_ROOT = 0x524F_4F54_4452_4157                  # "ROOTDRAW"
M64 = (1 << 64) - 1
METRICS = ("win", "blinds", "ante")


def splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def world_seed(root: int, world: int) -> int:
    """World seed of (root index, world index): shared by every candidate of
    the root (common random numbers)."""
    return splitmix(SALT_WORLD ^ splitmix(root * 0x100000001B3 + world))


def root_draw(seed: str, n: int) -> int:
    """Fixed-seed choice of the root among a game's n eligible shops."""
    h = int.from_bytes(hashlib.blake2b(f"{SALT_ROOT}:{seed}".encode(), digest_size=8).digest(), "little")
    return h % n


def panel_seed(i: int) -> str:
    return f"{PANEL}{i:05d}"


def field(buf: np.ndarray, fs: dict) -> np.ndarray:
    off, ln = fs["offset"], fs["len"]
    return buf[:, off:off + ln].reshape((buf.shape[0],) + tuple(fs["shape"]))


def row_hash(arrays: dict, i: int) -> str:
    h = hashlib.blake2b(digest_size=12)
    for k in ("obs_f", "obs_i", "mask_b", "mask_i"):
        h.update(np.ascontiguousarray(arrays[k][i]).tobytes())
    return h.hexdigest()


def row_hash_8slot(arrays: dict, i: int) -> str:
    """`row_hash` as the 8-slot build (218-row `sub_play`) computed it: roots
    collected before the hand window grew to 10 slots carry this hash. The two
    layouts agree on every field but the extra `sub_play` rows, which are zero
    at a shop root, so a rebuilt root verifies against either."""
    h = hashlib.blake2b(digest_size=12)
    of = arrays["obs_f"][i]
    for name, fs in _OF.items():
        sl = of[fs["offset"]:fs["offset"] + fs["len"]]
        if name == "sub_play":
            sl = sl[:218 * fs["shape"][-1]]
        h.update(np.ascontiguousarray(sl).tobytes())
    for k in ("obs_i", "mask_b", "mask_i"):
        h.update(np.ascontiguousarray(arrays[k][i]).tobytes())
    return h.hexdigest()


def env_config(args) -> dict:
    cfg = {"unlock_mode": args.unlock, "stake": args.stake}
    cfg.update(json.loads(args.env_json))
    return cfg


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def file_digest(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Policy driving (torch, imported lazily so --analyse needs no torch)
# ---------------------------------------------------------------------------

class Actor:
    """Greedy net over a packed vec env's bound buffers (evalkit.run_panel's
    static path: host buffers -> device -> act_packed)."""

    def __init__(self, ckpt: str, device: str, amp: str, torch_threads: int, cuda_graph: bool = True):
        import torch
        import evalkit
        import packed as P
        from policy import needy_count_np, pick_ext, pick_k, token_counts_np
        self.torch, self.P = torch, P
        self.pick_k, self.token_counts_np = pick_k, token_counts_np
        self.pick_ext, self.needy_count_np = pick_ext, needy_count_np
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, torch_threads))
        self.amp = None
        if amp == "bf16" or (amp == "auto" and self.device.type == "cuda"):
            self.amp = torch.bfloat16
        self.pol = evalkit.load_policy(ckpt, self.device)
        if getattr(self.pol, "obs_r5", False):
            raise SystemExit("shop_oracle is a revision-4 tool (obs_version 4): this checkpoint is an env-revision-5 "
                             "net (obs_r5).")
        self.pol.eval()
        # CUDA: replay the greedy forward from CUDA graphs (policy.GraphActor,
        # one per batch size), falling back to eager if capture fails.
        self.use_graph = cuda_graph and self.device.type == "cuda"
        self.graphs: dict[int, object] = {}

    def buffers(self, n: int):
        host, arrays = self.P.alloc_buffers(n, pin_memory=self.device.type == "cuda")
        dev = {k: self.torch.empty_like(host[k], device=self.device)
               for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
        return host, arrays, dev

    def act(self, host, arrays, dev):
        """Greedy actions for every row: (ipack int64 [N, cols], prob float [N])."""
        torch = self.torch
        if self.use_graph:
            n = arrays["obs_f"].shape[0]
            obs_np = self.P.obs_dict(arrays["obs_f"], arrays["obs_i"])
            mask_np = self.P.mask_dict(arrays["mask_b"], arrays["mask_i"], int_dtype=None)
            ga = self.graphs.get(n)
            if ga is None:
                try:
                    from policy import GraphActor
                    with torch.no_grad():
                        ga = GraphActor(self.pol, obs_np, mask_np, amp_dtype=self.amp, greedy=True)
                    self.graphs[n] = ga
                except Exception as e:  # noqa: BLE001
                    print(f"[actor] CUDA-graph capture failed ({e!r}); using the eager forward", flush=True)
                    self.use_graph = False
            if self.use_graph:
                with torch.no_grad():
                    out = ga(obs_np, mask_np)
                    ip = out["ipack"].cpu().numpy()
                    prob = torch.exp(out["fpack"][:, 0].float()).cpu().numpy()
                return ip, prob
        obs_host = self.P.obs_dict(arrays["obs_f"], arrays["obs_i"])
        k = self.pick_k(int(self.token_counts_np(obs_host).max()), getattr(self.pol, "k_buckets", (16, 24, 32, 45)))
        with torch.no_grad():
            for key in dev:
                dev[key].copy_(host[key], non_blocking=True)
            obs = self.P.obs_dict(dev["obs_f"], dev["obs_i"])
            masks = self.P.mask_dict(dev["mask_b"], dev["mask_i"])
            with torch.autocast(self.device.type, dtype=self.amp or torch.float32,
                                enabled=self.amp is not None), \
                    self.pol.with_ext(self.pick_ext(self.needy_count_np(obs_host), arrays["obs_f"].shape[0])):
                ipack, fpack = self.pol.act_packed(obs, masks, True, k_tokens=k)
            ip = ipack.cpu().numpy()
            prob = torch.exp(fpack[:, 0].float()).cpu().numpy()
        return ip, prob


def ipack_rows(ip: np.ndarray) -> np.ndarray:
    """ipack -> [N, 7] action rows (a_type, a_sub, a_ptr, tgt0..2, ntgt)."""
    from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE
    out = np.empty((ip.shape[0], 7), dtype=np.int64)
    out[:, 0] = ip[:, IP_TYPE]
    out[:, 1] = ip[:, IP_SUB]
    out[:, 2] = ip[:, IP_PTR]
    out[:, 3:6] = ip[:, IP_TGT:IP_TGT + MAX_TGT]
    out[:, 6] = ip[:, IP_NTGT]
    return out


def step_rows(vec, rows: np.ndarray) -> int:
    return vec.step_arrays(np.ascontiguousarray(rows[:, 0]), np.ascontiguousarray(rows[:, 1]),
                           np.ascontiguousarray(rows[:, 2]), np.ascontiguousarray(rows[:, 3:6]),
                           np.ascontiguousarray(rows[:, 6]))


def apply_guard(arrays: dict, consec: np.ndarray, guard: int) -> None:
    if guard >= 0:
        off = _MB["action_type_mask"]["offset"]
        arrays["mask_b"][consec >= guard, off + A_MOVE_J] = 0


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def action_kind(row, shop_kind) -> str:
    t = int(row[0])
    if t == A_BUY:
        return KIND_OF_BUY.get(shop_kind[int(row[2])], "buy_other")
    return {A_END_SHOP: "leave", A_REROLL: "reroll", A_OPEN_PACK: "pack",
            A_SELL_JOKER: "sell_joker", A_SELL_CONS: "sell_consumable",
            A_USE_CONS: "use_consumable", A_BUY_USE: "buy_and_use",
            A_MOVE_J: "move_joker"}.get(t, f"type{t}")


def shop_context(arrays: dict, i: int):
    """(kind name per shop row, catalog key per shop row) at lane i."""
    shop = field(arrays["obs_f"], _OF["shop"])[i]
    ids = field(arrays["obs_i"], _OI["shop_id"])[i]
    s_kind = 1                                     # spec.rs S_KIND
    kinds, keys = [], []
    for r in range(shop.shape[0]):
        oh = shop[r, s_kind:s_kind + 5]
        kinds.append(SHOP_KINDS[int(oh.argmax())] if oh.max() > 0.5 else "")
        keys.append(CATALOG[int(ids[r])] if 0 < int(ids[r]) < len(CATALOG) else "")
    return kinds, keys


def build_candidates(arrays: dict, i: int, net_row, max_cand: int):
    """Candidate first actions at the root in lane i: the net's action, leave,
    reroll, buy each legal shop row (slot order), open each legal pack; capped at
    max_cand keeping that order. Returns (candidates, dropped, legal)."""
    kinds, keys = shop_context(arrays, i)
    tm = field(arrays["mask_b"], _MB["action_type_mask"])[i]
    buy = field(arrays["mask_b"], _MB["shop_mask"])[i]
    packs = field(arrays["mask_b"], _MB["pack_open_mask"])[i]

    def enc(t, ptr=-1):
        return [t, -1, ptr, -1, -1, -1, 0]

    legal = []
    if tm[A_END_SHOP]:
        legal.append(dict(enc=enc(A_END_SHOP), kind="leave", label="end_shop"))
    if tm[A_REROLL]:
        legal.append(dict(enc=enc(A_REROLL), kind="reroll", label="reroll"))
    if tm[A_BUY]:
        for r in range(min(len(buy), N_SHOP_ROWS_BUY)):
            if buy[r]:
                legal.append(dict(enc=enc(A_BUY, r), kind=KIND_OF_BUY.get(kinds[r], "buy_other"),
                                  label=f"buy[{r}] {keys[r]}"))
    if tm[A_OPEN_PACK]:
        for p in range(len(packs)):
            if packs[p]:
                row = 7 + p                        # spec.rs SHOP_PACK_ROW0
                legal.append(dict(enc=enc(A_OPEN_PACK, p), kind="pack",
                                  label=f"open[{p}] {keys[row] if row < len(keys) else ''}"))
    net = [int(x) for x in net_row]
    net_key = (net[0], net[2] if net[0] in (A_BUY, A_OPEN_PACK) else -1)
    cands = []
    nk = action_kind(net, kinds)
    found = False
    for c in legal:
        if (c["enc"][0], c["enc"][2]) == net_key and net[0] in (A_END_SHOP, A_REROLL, A_BUY, A_OPEN_PACK):
            found = True
    if not found:
        label = f"net {nk}"
        if net[0] == A_BUY:
            label += f" [{net[2]}] {keys[net[2]]}"
        cands.append(dict(enc=net, kind=nk, label=label, is_net=True))
    for c in legal:
        is_net = found and (c["enc"][0], c["enc"][2]) == net_key
        cands.append(dict(c, is_net=is_net))
    # order: net, leave, reroll, rows in slot order (stable sort on priority)
    pri = lambda c: 0 if c["is_net"] else (1 if c["kind"] == "leave" else 2 if c["kind"] == "reroll" else 3)  # noqa: E731
    cands.sort(key=pri)
    kept, dropped = cands[:max_cand], cands[max_cand:]
    for j, c in enumerate(kept):
        c["id"] = j
    return kept, [c["label"] for c in dropped], [c["label"] for c in legal]


# ---------------------------------------------------------------------------
# Phase 1: collect roots
# ---------------------------------------------------------------------------

def collect(args, run: Path) -> None:
    roots_path = run / "roots.jsonl"
    if roots_path.exists():
        print(f"[collect] {roots_path} exists ({sum(1 for _ in open(roots_path))} roots): skipped")
        return
    actor = Actor(args.ckpt, args.device, args.amp, args.torch_threads, not args.no_cuda_graph)
    cfg = env_config(args)
    if cfg.get("obs_version", 3) == 4 and not actor.pol.obs_v4:
        raise SystemExit("obs_version 4 env but the checkpoint is not an obs-v4 net")
    guard = args.guard_moves if args.guard_moves is not None else (-1 if cfg.get("obs_version") == 4 else 2)
    roots: list[dict] = []
    g0 = 0
    t0 = time.time()
    steps_total = 0
    while len(roots) < args.roots and g0 < args.max_games:
        n = min(args.chunk, args.max_games - g0)
        seeds = [panel_seed(g0 + i) for i in range(n)]
        vec = be.BalatroVecEnv(n, cfg, threads=args.threads)
        host, arrays, dev = actor.buffers(n)
        vec.bind_buffers(arrays)
        vec.reset_arrays(seeds)
        vec.set_hold(list(range(n)), True)
        hist: list[list] = [[] for _ in range(n)]
        elig: list[list] = [[] for _ in range(n)]
        active = np.ones(n, dtype=bool)
        consec = np.zeros(n, dtype=np.int64)
        prev_state = np.full(n, -1)
        steps = np.zeros(n, dtype=np.int64)
        gl = _OF["global"]
        while active.any():
            apply_guard(arrays, consec, guard)
            state = arrays["obs_f"][:, gl["offset"]:gl["offset"] + 6].argmax(1)
            ip, prob = actor.act(host, arrays, dev)
            rows = ipack_rows(ip)
            rows[~active, 0] = -1
            for i in np.nonzero(active & (state == ST_SHOP) & (prev_state == ST_ROUND_EVAL))[0]:
                info = vec.lane_info(int(i))
                if info["ante"] < args.min_ante:
                    continue
                bs = info["blind_states"]
                beaten = "boss" if all(b == "Upcoming" for b in bs) else ("big" if bs[1] == "Defeated" else "small")
                cands, dropped, legal = build_candidates(arrays, i, rows[i], args.max_cand)
                kinds, keys = shop_context(arrays, i)
                elig[i].append(dict(
                    t=len(hist[i]), ante=info["ante"], round=info["round"], beaten=beaten,
                    dollars=info["dollars"], n_jokers=info["n_jokers"], joker_slots=info["joker_slots"],
                    free_slots=info["joker_slots"] - info["n_jokers"],
                    post_boss_window=info["next_ante_hidden"],
                    net_action=[int(x) for x in rows[i]], net_prob=float(prob[i]),
                    net_kind=action_kind(rows[i], kinds), shop=[k for k in keys if k],
                    legal=legal, candidates=cands, dropped=dropped, obs_hash=row_hash(arrays, i)))
            prev_state = np.where(active, state, prev_state)
            for i in np.nonzero(active)[0]:
                hist[i].append([int(x) for x in rows[i]])
            consec = np.where(rows[:, 0] == A_MOVE_J, consec + 1, 0)
            step_rows(vec, rows)
            steps += active
            steps_total += int(active.sum())
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            ended = active & (done | (steps >= args.step_cap))
            active &= ~ended
        for i in range(n):
            if len(roots) >= args.roots:
                break
            if not elig[i]:
                continue
            k = root_draw(seeds[i], len(elig[i]))
            e = elig[i][k]
            roots.append(dict(root=len(roots), seed=seeds[i], game=g0 + i, n_eligible=len(elig[i]),
                              shop_index=k, hist=hist[i][:e["t"]], **{x: y for x, y in e.items() if x != "t"}))
        g0 += n
        print(f"[collect] games {g0}, roots {len(roots)}/{args.roots}, "
              f"{steps_total / max(time.time() - t0, 1e-9):,.0f} steps/s", flush=True)
    if len(roots) < args.roots:
        print(f"[collect] WARNING: only {len(roots)} roots in {g0} games (--max-games)")
    tmp = roots_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in roots:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, roots_path)
    nc = [len(r["candidates"]) for r in roots]
    print(f"[collect] {len(roots)} roots written; candidates per root mean {np.mean(nc):.2f} "
          f"(min {min(nc)}, max {max(nc)}), dropped by the cap in {sum(bool(r['dropped']) for r in roots)} roots")


def load_roots(run: Path) -> list[dict]:
    with open(run / "roots.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Phase 2: rollouts
# ---------------------------------------------------------------------------

def load_results(run: Path) -> list[dict]:
    out = []
    sd = run / "shards"
    if sd.exists():
        for p in sorted(sd.glob("*.jsonl")):
            with open(p) as f:
                out.extend(json.loads(line) for line in f if line.strip())
    return out


class ShardWriter:
    def __init__(self, run: Path, every_jobs: int, every_s: float):
        self.dir = run / "shards"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buf: list[dict] = []
        self.every_jobs, self.every_s = every_jobs, every_s
        self.last = time.time()
        self.n_written = 0

    def add(self, rec: dict) -> None:
        self.buf.append(rec)
        if len(self.buf) >= self.every_jobs or time.time() - self.last >= self.every_s:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        name = f"part-{time.time_ns()}-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl"
        tmp = self.dir / (name + ".tmp")
        with open(tmp, "w") as f:
            for r in self.buf:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        os.replace(tmp, self.dir / name)
        self.n_written += len(self.buf)
        self.buf = []
        self.last = time.time()


def rebuild_roots(vec, arrays, roots: list[dict], lanes: int) -> dict:
    """Replay each root's action history from its seed (no policy) and
    snapshot the lane at the root; verifies the root's obs hash. -> {root: handle}."""
    handles: dict[int, int] = {}
    for b0 in range(0, len(roots), lanes):
        batch = roots[b0:b0 + lanes]
        n = vec.num_envs
        seeds = [r["seed"] for r in batch] + [panel_seed(0)] * (n - len(batch))
        vec.reset_arrays(seeds)
        vec.set_hold(list(range(n)), True)
        hl = [np.asarray(r["hist"], dtype=np.int64).reshape(-1, 7) for r in batch]
        tmax = max(len(h) for h in hl)
        for t in range(tmax + 1):
            for j, h in enumerate(hl):
                if len(h) == t:
                    got = row_hash(arrays, j)
                    if got != batch[j]["obs_hash"] and row_hash_8slot(arrays, j) == batch[j]["obs_hash"]:
                        got = batch[j]["obs_hash"]       # collected on the 8-slot build, same state
                    if got != batch[j]["obs_hash"]:
                        raise RuntimeError(f"root {batch[j]['root']} ({batch[j]['seed']}): rebuilt state "
                                           f"differs from the collected one (obs hash {got} != {batch[j]['obs_hash']})")
                    handles[batch[j]["root"]] = vec.snapshot(j)
            if t == tmax:
                break
            rows = np.full((n, 7), -1, dtype=np.int64)
            rows[:, 6] = 0
            for j, h in enumerate(hl):
                if t < len(h):
                    rows[j] = h[t]
            step_rows(vec, rows)
    return handles


def rollouts(args, run: Path) -> None:
    roots = load_roots(run)
    meta_path = run / "rollouts.json"
    meta = dict(worlds=args.worlds, step_cap=args.step_cap, ckpt_sha1=file_digest(args.ckpt),
                env=env_config(args))
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for k in ("step_cap", "ckpt_sha1", "env"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"[rollouts] {k} differs from the run's first rollouts invocation "
                                 f"({old.get(k)} != {meta[k]}); use a new --run-dir")
        if old["worlds"] != args.worlds:
            print(f"[rollouts] --worlds {args.worlds} (was {old['worlds']}): world seeds depend only on "
                  f"(root, world), so the existing results stay valid")
    write_json(meta_path, meta)
    done = {(d["r"], d["c"], d["w"]) for d in load_results(run)}
    jobs = [(r["root"], c["id"], w) for r in roots for w in range(args.worlds) for c in r["candidates"]
            if (r["root"], c["id"], w) not in done]
    total = sum(len(r["candidates"]) for r in roots) * args.worlds
    print(f"[rollouts] {len(roots)} roots, {total} jobs, {total - len(jobs)} already done, {len(jobs)} to run",
          flush=True)
    if not jobs:
        return
    if args.max_jobs:
        print(f"[rollouts] --max-jobs {args.max_jobs}: this invocation stops after that many jobs")
    actor = Actor(args.ckpt, args.device, args.amp, args.torch_threads, not args.no_cuda_graph)
    cfg = env_config(args)
    guard = args.guard_moves if args.guard_moves is not None else (-1 if cfg.get("obs_version") == 4 else 2)
    L = max(1, min(args.lanes, len(jobs)))
    vec = be.BalatroVecEnv(L, cfg, threads=args.threads)
    host, arrays, dev = actor.buffers(L)
    vec.bind_buffers(arrays)
    by_root = {r["root"]: r for r in roots}
    need = sorted({j[0] for j in jobs})
    t0 = time.time()
    handles = rebuild_roots(vec, arrays, [by_root[r] for r in need], L)
    print(f"[rollouts] rebuilt {len(handles)} roots in {time.time() - t0:.1f}s", flush=True)
    vec.set_hold(list(range(L)), True)
    cand = {(r["root"], c["id"]): np.asarray(c["enc"], dtype=np.int64) for r in roots for c in r["candidates"]}

    writer = ShardWriter(run, args.flush_jobs, args.flush_s)
    lane_job: list = [None] * L
    first = np.zeros(L, dtype=bool)
    steps = np.zeros(L, dtype=np.int64)
    blinds = np.zeros(L, dtype=np.int64)
    consec = np.zeros(L, dtype=np.int64)
    qi = 0

    def assign(lanes_):
        nonlocal qi
        ls, hs, ws = [], [], []
        for lane in lanes_:
            if qi >= len(jobs) or (args.max_jobs and qi >= args.max_jobs):
                lane_job[lane] = None
                continue
            r, c, w = jobs[qi]
            qi += 1
            lane_job[lane] = (r, c, w)
            ls.append(int(lane))
            hs.append(handles[r])
            ws.append(world_seed(r, w))
            first[lane] = True
            steps[lane] = blinds[lane] = consec[lane] = 0
        if ls:
            vec.restore(ls, hs, ws)

    assign(range(L))
    n_done = n_steps = 0
    t_run = t_log = time.time()
    while any(j is not None for j in lane_job):
        active = np.array([j is not None for j in lane_job])
        apply_guard(arrays, consec, guard)
        ip, _ = actor.act(host, arrays, dev)
        rows = ipack_rows(ip)
        for lane in np.nonzero(first)[0]:
            rows[lane] = cand[lane_job[lane][:2]]
        first[:] = False
        rows[~active, 0] = -1
        consec = np.where(rows[:, 0] == A_MOVE_J, consec + 1, 0)
        step_rows(vec, rows)
        steps += active
        n_steps += int(active.sum())
        blinds += active & (arrays["blind_cleared"] > 0)
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        capped = active & ~done & (steps >= args.step_cap)
        fin = np.nonzero(active & (done | capped))[0]
        for lane in fin:
            r, c, w = lane_job[lane]
            trunc = bool(arrays["truncated"][lane]) or bool(capped[lane])
            writer.add(dict(r=r, c=c, w=w, won=int(bool(arrays["final_won"][lane]) and not capped[lane]),
                            ante=int(arrays["final_ante"][lane]), blinds=int(blinds[lane]),
                            steps=int(steps[lane]), trunc=int(trunc)))
            n_done += 1
        if len(fin):
            assign(fin)
        now = time.time()
        if now - t_log >= args.log_s:
            dt = now - t_run
            left = len(jobs) - n_done if not args.max_jobs else min(args.max_jobs, len(jobs)) - n_done
            print(f"[rollouts] {n_done}/{len(jobs)} jobs  {n_steps / dt:,.0f} steps/s  "
                  f"{n_done / dt:,.1f} jobs/s  {n_steps / max(n_done, 1):.0f} steps/job  "
                  f"ETA {left / max(n_done / dt, 1e-9) / 60:.1f} min", flush=True)
            t_log = now
    writer.flush()
    dt = time.time() - t_run
    print(f"[rollouts] {n_done} jobs, {n_steps:,} steps in {dt:.1f}s: {n_steps / max(dt, 1e-9):,.0f} steps/s, "
          f"{n_done / max(dt, 1e-9):.2f} jobs/s, {n_steps / max(n_done, 1):.1f} steps/job", flush=True)
    write_json(run / "throughput.json", dict(device=args.device, lanes=L, jobs=n_done, steps=n_steps, wall_s=dt,
                                             steps_per_s=n_steps / max(dt, 1e-9), steps_per_job=n_steps / max(n_done, 1)))


# ---------------------------------------------------------------------------
# Phase 3: analysis (numpy only)
# ---------------------------------------------------------------------------

Z80 = 1.959964 + 0.841621        # two-sided 5% test, 80% power


def boot_ci(stat_fn, n: int, B: int, rng: np.random.Generator):
    """Percentile bootstrap over roots: stat_fn(idx) -> float or array."""
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(B)])
    return np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0), np.nanstd(vals, axis=0)


def per_root_tables(roots: list[dict], results: list[dict]):
    """-> list of dicts with Y[metric] arrays [C, M] (worlds complete for every
    candidate), the net index, candidate kinds and the context."""
    by = {}
    for d in results:
        by.setdefault(d["r"], {})[(d["c"], d["w"])] = d
    out = []
    for r in roots:
        res = by.get(r["root"], {})
        C = len(r["candidates"])
        ws = sorted({w for (_, w) in res})
        ws = [w for w in ws if all((c, w) in res for c in range(C))]
        if len(ws) < 4:
            continue
        Y = {}
        for m, key in (("win", "won"), ("blinds", "blinds"), ("ante", "ante")):
            Y[m] = np.array([[res[(c, w)][key] for w in ws] for c in range(C)], dtype=np.float64)
        trunc = sum(res[(c, w)]["trunc"] for c in range(C) for w in ws)
        net = next(i for i, c in enumerate(r["candidates"]) if c["is_net"])
        out.append(dict(r=r, Y=Y, worlds=np.array(ws), net=net, trunc=trunc,
                        kinds=[c["kind"] for c in r["candidates"]],
                        labels=[c["label"] for c in r["candidates"]]))
    return out


def select(means: np.ndarray, net: int) -> int:
    """argmax with ties going to the net's action, then the lower index."""
    best = means.max()
    if means[net] >= best:
        return net
    return int(np.flatnonzero(means >= best)[0])


def analyse(args, run: Path) -> dict:
    import warnings
    with warnings.catch_warnings():
        # NaN slices (no pairs in a bootstrap draw, single-root groups) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        return _analyse(args, run)


def _analyse(args, run: Path) -> dict:
    roots = load_roots(run)
    results = load_results(run)
    T = per_root_tables(roots, results)
    R = len(T)
    if R == 0:
        raise SystemExit("[analyse] no root has >= 4 complete worlds")
    rng = np.random.default_rng(args.boot_seed)
    B = args.boot
    prim = args.primary
    lines: list[str] = []
    P = lambda s="": lines.append(s)  # noqa: E731
    M = np.array([len(t["worlds"]) for t in T])
    C = np.array([t["Y"]["win"].shape[0] for t in T])
    n_trunc = sum(t["trunc"] for t in T)
    n_jobs = int((M * C).sum())

    # ---- per-root quantities ------------------------------------------------
    pr = {m: dict(var_c=np.zeros(R), var_n=np.zeros(R), cov=np.zeros(R), npair=np.zeros(R),
                  g=np.zeros(R), gdir=np.zeros((R, 2)), chg=np.zeros((R, 2), bool), sel=np.zeros((R, 2), int),
                  tau2=np.full(R, np.nan), obs_spread=np.full(R, np.nan), noise_mean=np.full(R, np.nan),
                  dev2=np.zeros(R), ndev=np.zeros(R)) for m in METRICS}
    cross = np.zeros((len(METRICS), len(METRICS), R))
    for i, t in enumerate(T):
        n = t["net"]
        ws = t["worlds"]
        A, Bh = (ws % 2 == 0), (ws % 2 == 1)
        if A.sum() < 2 or Bh.sum() < 2:
            A = np.arange(len(ws)) < len(ws) // 2
            Bh = ~A
        for mi, m in enumerate(METRICS):
            Y = t["Y"][m]
            Cn, Mw = Y.shape
            q = pr[m]
            for c in range(Cn):
                if c == n:
                    continue
                q["var_c"][i] += Y[c].var(ddof=1)
                q["var_n"][i] += Y[n].var(ddof=1)
                q["cov"][i] += np.cov(Y[c], Y[n], ddof=1)[0, 1]
                q["npair"][i] += 1
                D = Y[c] - Y[n]
                q["dev2"][i] += D.mean() ** 2 - D.var(ddof=1) / Mw
                q["ndev"][i] += 1
            mA, mB = Y[:, A].mean(1), Y[:, Bh].mean(1)
            sA, sB = select(mA, n), select(mB, n)
            q["sel"][i] = (sA, sB)
            q["gdir"][i] = (mB[sA] - mB[n], mA[sB] - mA[n])
            q["chg"][i] = (sA != n, sB != n)
            q["g"][i] = q["gdir"][i].mean()
            # cross: select on metric m, evaluate on every metric
            for mj, m2 in enumerate(METRICS):
                Y2 = t["Y"][m2]
                cross[mi, mj, i] = 0.5 * ((Y2[sA, Bh].mean() - Y2[n, Bh].mean()) + (Y2[sB, A].mean() - Y2[n, A].mean()))
            if Cn >= 2:
                mc, mw, mm = Y.mean(1), Y.mean(0), Y.mean()
                ms_c = Mw * ((mc - mm) ** 2).sum() / (Cn - 1)
                resid = Y - mc[:, None] - mw[None, :] + mm
                ms_e = (resid ** 2).sum() / ((Cn - 1) * (Mw - 1))
                q["tau2"][i] = (ms_c - ms_e) / Mw
                q["obs_spread"][i] = mc.var(ddof=1)
                q["noise_mean"][i] = ms_e / Mw

    def mean_ci(x, idx_fn=None):
        x = np.asarray(x, dtype=np.float64)
        est = float(np.nanmean(x))
        lo, hi, se = boot_ci(lambda idx: np.nanmean(x[idx]), len(x), B, rng)
        return est, float(lo), float(hi), float(se)

    report: dict = dict(n_roots=R, n_jobs=n_jobs, worlds_per_root=dict(min=int(M.min()), max=int(M.max()), mean=float(M.mean())),
                        candidates_per_root=float(C.mean()), truncated_rollouts=int(n_trunc), primary=prim)

    P("=" * 78)
    P(f"SHOP ORACLE  run {run}")
    P(f"{R} roots x {C.mean():.2f} candidates (mean) x {M.mean():.0f} worlds = {n_jobs:,} rollouts "
      f"({n_trunc} truncated by the step cap)")
    P(f"roots with a real choice (>= 2 candidates): {(C >= 2).sum()}; halves A / B = even / odd worlds")
    P("=" * 78)

    # ---- (i) power --------------------------------------------------------------
    P("")
    P("(i) POWER  (paired = candidate minus the net's action, same world; CRN = common random numbers)")
    report["power"] = {}
    for m in METRICS:
        q = pr[m]
        npair = q["npair"]
        ok = npair > 0

        def pooled(idx):
            vc, vn, cv, nn = q["var_c"][idx].sum(), q["var_n"][idx].sum(), q["cov"][idx].sum(), npair[idx].sum()
            if nn == 0:
                return np.array([np.nan, np.nan, np.nan])
            sd = math.sqrt(max(vc + vn - 2 * cv, 0) / nn)
            rho = cv / math.sqrt(vc * vn) if vc > 0 and vn > 0 else np.nan
            return np.array([sd, rho, math.sqrt((vc + vn) / nn)])

        est = pooled(np.arange(R))
        lo, hi, _ = boot_ci(pooled, R, B, rng)
        sd, rho, sd_unpaired = est
        Mm = float(M.mean())
        g_se_boot = boot_ci(lambda idx: q["g"][idx].mean(), R, B, rng)[2]
        mde = dict(
            per_decision_all_worlds=Z80 * sd / math.sqrt(Mm),
            per_decision_half=Z80 * sd / math.sqrt(Mm / 2),
            pooled_noise_only=Z80 * sd / math.sqrt(Mm * R),
            pooled_replicated_gain=Z80 * float(g_se_boot),
        )
        report["power"][m] = dict(paired_sd=sd, paired_sd_ci=[float(lo[0]), float(hi[0])], crn_corr=rho,
                                  crn_corr_ci=[float(lo[1]), float(hi[1])], unpaired_sd=sd_unpaired,
                                  n_pairs=int(npair.sum()), roots_with_pairs=int(ok.sum()), mde=mde)
        unit = {"win": "P(win)", "blinds": "blinds", "ante": "antes"}[m]
        P(f"  [{m}]  paired SD per world {sd:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]   CRN correlation {rho:.3f} "
          f"[{lo[1]:.3f}, {hi[1]:.3f}]   (unpaired SD {sd_unpaired:.3f})")
        P(f"         minimum detectable effect (5% two-sided, 80% power), in {unit}:")
        P(f"           one decision, one candidate vs the net, all {Mm:.0f} worlds : {mde['per_decision_all_worlds']:.3f}")
        P(f"           one decision, choosing on M/2 = {Mm / 2:.0f} worlds          : {mde['per_decision_half']:.3f}")
        P(f"           replicated gain over {R} roots (bootstrap SE)    : {mde['pooled_replicated_gain']:.4f}"
          f"   (noise-only floor {mde['pooled_noise_only']:.4f})")

    # ---- (ii) replicated gain ------------------------------------------------------
    P("")
    P("(ii) REPLICATED GAIN of 'choose the first action by M/2 fair futures' (select on half A, measure on B,")
    P("     and the reverse, averaged; ties go to the net's action). ~0 under the null by construction.")
    report["replicated_gain"] = {}
    for m in METRICS:
        est, lo, hi, se = mean_ci(pr[m]["g"])
        report["replicated_gain"][m] = dict(mean=est, ci=[lo, hi], se=se)
        unit = {"win": "P(win)", "blinds": "blinds cleared", "ante": "final ante"}[m]
        P(f"  select by {m:<6}: gain {est:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  ({unit})")
    P("  cross table (rows: metric used to select, columns: gain measured in):")
    P("  " + " " * 10 + "".join(f"{m2:>28}" for m2 in METRICS))
    report["cross"] = {}
    for mi, m in enumerate(METRICS):
        cells = []
        for mj, m2 in enumerate(METRICS):
            est, lo, hi, _ = mean_ci(cross[mi, mj])
            report["cross"][f"{m}->{m2}"] = dict(mean=est, ci=[lo, hi])
            cells.append(f"{est:+.4f} [{lo:+.3f}, {hi:+.3f}]")
        P(f"  {m:<10}" + "".join(f"{c:>28}" for c in cells))

    # ---- (iii) change rate -----------------------------------------------------------
    P("")
    P("(iii) HOW OFTEN the selected first action differs from the net's, and the gain on those decisions")
    report["changes"] = {}
    for m in METRICS:
        q = pr[m]
        chg = q["chg"].reshape(-1)
        gd = q["gdir"].reshape(-1)
        rate = float(chg.mean())

        def changed_gain(idx):
            c = q["chg"][idx].reshape(-1)
            return q["gdir"][idx].reshape(-1)[c].mean() if c.any() else np.nan

        lo, hi, _ = boot_ci(lambda idx: q["chg"][idx].mean(), R, B, rng)
        cg = float(gd[chg].mean()) if chg.any() else float("nan")
        clo, chi, _ = boot_ci(changed_gain, R, B, rng)
        report["changes"][m] = dict(rate=rate, rate_ci=[float(lo), float(hi)], gain_when_changed=cg,
                                    gain_when_changed_ci=[float(clo), float(chi)], n_changed=int(chg.sum()))
        P(f"  [{m}]  changed in {rate:.1%} of decisions [{lo:.1%}, {hi:.1%}] ({int(chg.sum())} of {len(chg)});"
          f"  gain per changed decision {cg:+.4f} [{clo:+.4f}, {chi:+.4f}]")

    # ---- (iv) variance components ------------------------------------------------------
    P("")
    P("(iv) TRUE BETWEEN-CANDIDATE SPREAD (randomized-block variance components per root:")
    P("     observed spread of candidate means minus the noise variance of a mean)")
    report["variance_components"] = {}
    for m in METRICS:
        q = pr[m]
        ok = ~np.isnan(q["tau2"])
        tau2 = q["tau2"][ok]

        def tau_stat(idx):
            v = q["tau2"][idx]
            v = v[~np.isnan(v)]
            return math.sqrt(max(v.mean(), 0)) if len(v) else np.nan

        def dev_stat(idx):
            nd = q["ndev"][idx].sum()
            return math.sqrt(max(q["dev2"][idx].sum() / nd, 0)) if nd else np.nan

        tau = math.sqrt(max(float(tau2.mean()), 0)) if len(tau2) else float("nan")
        lo, hi, _ = boot_ci(tau_stat, R, B, rng)
        dv = dev_stat(np.arange(R))
        dlo, dhi, _ = boot_ci(dev_stat, R, B, rng)
        report["variance_components"][m] = dict(
            true_sd_between_candidates=tau, ci=[float(lo), float(hi)],
            observed_spread_var=float(np.nanmean(q["obs_spread"])), noise_var_of_mean=float(np.nanmean(q["noise_mean"])),
            true_rms_vs_net=dv, true_rms_vs_net_ci=[float(dlo), float(dhi)], roots=int(ok.sum()))
        P(f"  [{m}]  true SD of candidate effects {tau:.4f} [{lo:.4f}, {hi:.4f}]   (observed spread var "
          f"{np.nanmean(q['obs_spread']):.5f} - noise var of a mean {np.nanmean(q['noise_mean']):.5f})")
        P(f"         true RMS difference of a candidate from the net's action {dv:.4f} [{dlo:.4f}, {dhi:.4f}]")

    # ---- (v) breakdowns ------------------------------------------------------------------
    P("")
    P(f"(v) BREAKDOWNS of the replicated gain (selection and gain in '{prim}')")
    q = pr[prim]
    report["breakdowns"] = {}

    def group_table(title, keys_per_root, per_dir=False):
        P(f"  by {title}:")
        rows = {}
        if per_dir:
            items = [(keys_per_root[i][d], q["gdir"][i, d], q["chg"][i, d]) for i in range(R) for d in range(2)]
        else:
            items = [(keys_per_root[i], q["g"][i], q["chg"][i].mean()) for i in range(R)]
        groups = sorted({k for k, _, _ in items}, key=lambda k: (str(type(k)), k))
        for k in groups:
            g = np.array([x for kk, x, _ in items if kk == k])
            c = np.array([x for kk, _, x in items if kk == k], dtype=np.float64)
            se = g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else float("nan")
            rows[str(k)] = dict(n=len(g), gain=float(g.mean()), ci95=[float(g.mean() - 1.96 * se), float(g.mean() + 1.96 * se)],
                                changed=float(c.mean()))
            P(f"    {str(k):<16} n={len(g):<5} gain {g.mean():+.4f} +/- {1.96 * se:.4f}   changed {c.mean():.1%}")
        report["breakdowns"][title] = rows

    sel_kind = [[T[i]["kinds"][q["sel"][i, d]] if q["chg"][i, d] else "net's action" for d in range(2)] for i in range(R)]
    group_table("kind of the selected action (per half)", sel_kind, per_dir=True)
    group_table("ante", [t["r"]["ante"] for t in T])

    def money(d):
        return "$0-4" if d < 5 else "$5-9" if d < 10 else "$10-19" if d < 20 else "$20-39" if d < 40 else "$40+"
    group_table("money", [money(t["r"]["dollars"]) for t in T])
    group_table("free joker slot", ["yes" if t["r"]["free_slots"] > 0 else "no" for t in T])
    group_table("blind just beaten", [t["r"]["beaten"] for t in T])
    group_table("net's own action", [t["r"]["net_kind"] for t in T])

    # ---- (vi) top roots ---------------------------------------------------------------------
    P("")
    P(f"(vi) THE {min(15, R)} ROOTS WITH THE LARGEST REPLICATED GAIN in '{prim}'")
    order = np.argsort(-q["g"], kind="stable")[:15]
    report["top"] = []
    for i in order:
        t = T[i]
        r = t["r"]
        Y = t["Y"]
        P(f"  root {r['root']} {r['seed']}  ante {r['ante']} after the {r['beaten']} blind  ${r['dollars']:.0f}  "
          f"jokers {r['n_jokers']}/{r['joker_slots']}  gain {q['g'][i]:+.3f}  (net: {r['net_kind']}, p={r['net_prob']:.2f})")
        P(f"     shop: {', '.join(r['shop'])}")
        top = dict(root=r["root"], seed=r["seed"], ante=r["ante"], beaten=r["beaten"], dollars=r["dollars"],
                   jokers=r["n_jokers"], slots=r["joker_slots"], gain=float(q["g"][i]), candidates=[])
        for c, lab in enumerate(t["labels"]):
            mark = ("N" if c == t["net"] else " ") + ("A" if q["sel"][i, 0] == c else " ") + ("B" if q["sel"][i, 1] == c else " ")
            P(f"     {mark} {lab:<34} win {Y['win'][c].mean():.3f}  blinds {Y['blinds'][c].mean():6.2f}  ante {Y['ante'][c].mean():.2f}")
            top["candidates"].append(dict(label=lab, net=c == t["net"], win=float(Y["win"][c].mean()),
                                          blinds=float(Y["blinds"][c].mean()), ante=float(Y["ante"][c].mean())))
        report["top"].append(top)
    P("     (N = the net's action, A / B = selected on half A / half B)")

    P("")
    P("WHAT THIS SHOWS AND WHAT IT DOES NOT")
    P("  A positive (ii) with a CI above 0 shows that choosing ONE shop decision by M/2 fair futures, with the")
    P("  same net then playing the rest of the run unchanged (including every later shop), beats the net's")
    P("  own choice by that much per decision. It bounds the value of one lookahead decision at these roots;")
    P("  it is NOT the gain of planning at every shop (gains at several shops do not simply add, and a")
    P("  planner's later decisions would change the states reached). A (ii) at ~0 with a small MDE means a")
    P("  one-step lookahead of this size cannot beat the net here; (iv) says how much true spread between the")
    P("  first actions exists at all, whether or not M/2 worlds can find it.")
    text = "\n".join(lines)
    print(text)
    (run / "analysis.txt").write_text(text + "\n")
    write_json(run / "analysis.json", report)
    return report


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--rollouts", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16"], help="auto = bf16 on cuda, off on cpu")
    ap.add_argument("--no-cuda-graph", action="store_true", help="cuda: eager forward instead of CUDA graphs")
    ap.add_argument("--vram-fraction", type=float, default=0.0)
    ap.add_argument("--torch-threads", type=int, default=4, help="torch CPU threads (device cpu)")
    ap.add_argument("--threads", type=int, default=4, help="env worker threads")
    # run settings (fixed by the run's first invocation, see FIXED)
    ap.add_argument("--stake", type=int, default=None, help="default 1")
    ap.add_argument("--unlock", default=None, help="default random")
    ap.add_argument("--env-json", default=None, help=f"default {FIXED['env_json']}")
    ap.add_argument("--guard-moves", type=int, default=None, help="evalkit loop guard; default -1 on obs v4, 2 on v3")
    ap.add_argument("--min-ante", type=int, default=None, help="default 2")
    ap.add_argument("--max-cand", type=int, default=None, help="default 8")
    # collect
    ap.add_argument("--roots", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=256, help="games played in parallel while collecting")
    ap.add_argument("--max-games", type=int, default=5000)
    # rollouts
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--lanes", type=int, default=512)
    ap.add_argument("--step-cap", type=int, default=4000)
    ap.add_argument("--max-jobs", type=int, default=0, help="stop this invocation after N jobs (resume later)")
    ap.add_argument("--flush-jobs", type=int, default=2000)
    ap.add_argument("--flush-s", type=float, default=60.0)
    ap.add_argument("--log-s", type=float, default=30.0)
    # analyse
    ap.add_argument("--primary", default="win", choices=list(METRICS))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=12345)
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    phases = [p for p in ("collect", "rollouts", "analyse") if getattr(args, p)] or ["collect", "rollouts", "analyse"]
    cfg_path = run / "config.json"
    if "collect" in phases or "rollouts" in phases:
        # The run's setting keys are fixed by its first invocation: later ones
        # inherit them (passing a different value is an error).
        old = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        for k, default in FIXED.items():
            mine = getattr(args, k)
            if k in old:
                if mine is not None and mine != old[k]:
                    raise SystemExit(f"--{k.replace('_', '-')} {mine!r} differs from the run dir's {old[k]!r}; "
                                     f"use a new --run-dir")
                setattr(args, k, old[k])
            elif mine is None:
                setattr(args, k, default)
        if not args.ckpt:
            args.ckpt = old.get("ckpt", "")
        if not args.ckpt:
            raise SystemExit("--ckpt is required for collect / rollouts")
        if not old:
            write_json(cfg_path, dict(ckpt=str(Path(args.ckpt).resolve()), panel=PANEL,
                                      **{k: getattr(args, k) for k in FIXED}))
        if args.device.startswith("cuda") and args.vram_fraction:
            import torch
            torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    if "collect" in phases:
        collect(args, run)
    if "rollouts" in phases:
        rollouts(args, run)
    if "analyse" in phases:
        analyse(args, run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
