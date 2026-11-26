"""BalatroAI trainer v3 — PPO on the packed array API with a CUDA-graph actor.

What changed vs train_v2.py (measured in the development log):
  * env: `step_arrays` writes obs/masks straight into pinned host buffers
    (no per-env Python objects) -> 4 non-blocking H2D copies per step;
  * acting: the static-shape policy forward replayed from CUDA graphs, one per
    token-compaction bucket K (policy.K_BUCKETS);
  * rollout storage stays packed on the GPU (4 tensors instead of 28);
  * update: 1 epoch, effective batch = `--batch` built from K-homogeneous
    micro-batches (gradient accumulation), whole-rollout advantage
    normalisation, heads/log-probs in fp32, encoder in bf16;
  * shared-machine manners: below-normal priority, capped rayon threads,
    pause when RAM is short, OOM back-off on the micro-batch size;
  * evaluation through evalkit (loop-guarded greedy, truncations reported,
    per-seed rows kept for paired comparisons).

Recipe defaults follow the only configuration that has reached >0.8 White
(run5/run6c): fresh net, hard-seed replay 30%, 1 epoch, lr 3e-4 -> 3e-5,
gamma 0.999, lambda 0.95, ent 0.01, outcome-only reward.

Usage:
  python train_v3.py --run-dir ../training/local/b0 --total-steps 300000000
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# numpy / torch are imported BELOW the supervisor dispatch: the supervising
# parent must stay tiny (importing torch alone costs ~0.5 GB RAM, ~1.6 GB commit).


def _early_threads() -> int:
    """Rayon reads RAYON_NUM_THREADS at first use; torch intra-op threads are
    capped too (the trainer's CPU work is the env pool, not torch)."""
    n = 0
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
        elif a.startswith("--threads="):
            n = int(a.split("=", 1)[1])
    return n


EXIT_YIELD = 75       # "temporary failure": yielded the machine, resume later
EXIT_NO_MEMORY = 3    # refused to start: not enough commit headroom


def supervise() -> int:
    """Keep a training run alive across memory pressure on the shared box.

    Waits until enough commit is free, launches the trainer as a child process
    (resuming from latest.pt when present), and relaunches it each time it
    yields. Any other exit code ends the supervision.
    """
    import subprocess
    from resguard import commit_free_gb, ram_free_gb
    # allow_abbrev=False: "--supervise" must not match "--supervise-poll-s"
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--need-commit-gb", type=float, default=10.0)
    ap.add_argument("--min-ram-gb", type=float, default=2.0)
    ap.add_argument("--supervise-poll-s", type=float, default=60.0)
    ap.add_argument("--max-restarts", type=int, default=5)
    args, _ = ap.parse_known_args()
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "checkpoints" / "latest.pt"
    crashes = 0

    def slog(msg: str):
        line = f"[supervisor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(run_dir / "supervisor.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    child_args = [a for a in sys.argv[1:] if a != "--supervise"]
    launches = 0
    while True:
        # Launch only when memory has been sufficient on two consecutive looks
        # (other jobs' GPU tests come and go within seconds).
        waited, streak, announced = 0.0, 0, False
        while streak < 2:
            if commit_free_gb() >= args.need_commit_gb and ram_free_gb() >= args.min_ram_gb:
                streak += 1
            else:
                streak = 0
                if not announced:
                    announced = True
                    slog(f"waiting: commit free {commit_free_gb():.1f} GB (need {args.need_commit_gb:.1f}), "
                         f"RAM free {ram_free_gb():.1f} GB (need {args.min_ram_gb:.1f})")
            if streak < 2:
                nap = min(args.supervise_poll_s, 20.0)
                time.sleep(nap)
                waited += nap
        cmd = [sys.executable, str(Path(__file__).resolve())] + child_args
        if latest.exists():
            # drop any stale --resume/--init-model: the run's own latest.pt wins
            cleaned, skip = [], False
            for a in child_args:
                if skip:
                    skip = False
                    continue
                if a in ("--resume", "--init-model"):
                    skip = True
                    continue
                if a.startswith(("--resume=", "--init-model=")):
                    continue
                cleaned.append(a)
            cmd = [sys.executable, str(Path(__file__).resolve())] + cleaned + ["--resume", str(latest)]
        launches += 1
        slog(f"launch #{launches} (waited {waited:.0f}s){' resume ' + str(latest) if latest.exists() else ''}")
        # the child's raw stdout/stderr go to files so a crash is never lost
        with open(run_dir / "child_stdout.log", "ab") as so:
            with open(run_dir / "child_stderr.log", "ab") as se:
                rc = subprocess.call(cmd, stdout=so, stderr=se)
        if rc == EXIT_YIELD or rc == EXIT_NO_MEMORY:
            # EXIT_NO_MEMORY: memory vanished between our check and the child's
            # own start check (another job grabbed it) - same remedy as a yield.
            slog("trainer yielded the machine; will relaunch when memory is back" if rc == EXIT_YIELD
                 else "trainer found too little memory at start; will retry when it is back")
            time.sleep(args.supervise_poll_s)
            continue
        if rc in (0, 2):         # done / non-finite loss
            slog(f"trainer exited with code {rc}; supervision ends")
            return rc
        # A crash (e.g. a rare-state bug or a CUDA fault). The traceback is in
        # crash.log / child_stderr.log. Resume from the last checkpoint, but
        # not forever: a deterministic crash must not loop all night.
        crashes += 1
        if crashes > args.max_restarts or not latest.exists():
            slog(f"trainer crashed with code {rc} (crash #{crashes}); not restarting "
                 f"({'restart cap reached' if latest.exists() else 'no checkpoint yet'})")
            return rc
        slog(f"trainer crashed with code {rc} (crash #{crashes} of max {args.max_restarts}); "
             f"restarting from {latest.name} — see crash.log")
        time.sleep(min(args.supervise_poll_s, 20.0))



if "--supervise" in sys.argv:        # lean parent: never imports torch / CUDA
    raise SystemExit(supervise())

import numpy as np  # noqa: E402
import torch  # noqa: E402

_T = _early_threads()
if _T > 0:
    os.environ.setdefault("RAYON_NUM_THREADS", str(_T))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import evalkit  # noqa: E402
import graph_update as GU  # noqa: E402
from policy import (  # noqa: E402
    BalatroPolicy, FP_LOGP, FP_VALUE, IP_COLS, IP_NTGT, IP_NTOK, IP_PTR, IP_SUB,
    IP_TGT, IP_TYPE, IP_VALID, K_BUCKETS, MAX_TGT, N_TOKENS, count_params,
    needy_count_np, pick_ext, pick_k, token_counts_np,
)
from resguard import (  # noqa: E402
    Guard, commit_free_gb, gpu_stats, lower_priority, process_commit_gb, ram_free_gb,
)

PACKED_KEYS = ("obs_f", "obs_i", "mask_b", "mask_i")


def explain_guard_row(policy, actor, i, run_dir, global_step, t, log):
    """A guard event (the policy chose an action type its own mask forbids): run the policy once more,
    eagerly, on that single row, with hooks on the action-type head and on the type skip connection,
    log which term is not finite, and save the row and the two outputs. Never raises."""
    try:
        caps = {}
        hooks = [policy.type_head.register_forward_hook(lambda _m, _i, o: caps.__setitem__("head", o.detach().float().cpu().numpy()))]
        if getattr(policy, "has_type_skip", False):
            hooks.append(policy.type_skip.register_forward_hook(
                lambda _m, inp, o: caps.update(skip=o.detach().float().cpu().numpy(), skip_in=inp[0].detach().float().cpu().numpy())))
        row = {k: actor.dev[k][i:i + 1] for k in PACKED_KEYS}
        try:
            with torch.no_grad(), torch.autocast(actor.device.type, dtype=actor.amp_dtype, enabled=actor.amp_dtype is not None):
                o = policy.forward(P.obs_dict(row["obs_f"], row["obs_i"]), P.mask_dict(row["mask_b"], row["mask_i"]), greedy=True)
        finally:
            for h in hooks:
                h.remove()

        def desc(name):
            v = caps.get(name)
            if v is None:
                return f"{name} -"
            fin = np.isfinite(v)
            return (f"{name} finite {bool(fin.all())} ({int((~fin).sum())} of {v.size} not)"
                    + (f" range [{float(v[fin].min()):.4g}, {float(v[fin].max()):.4g}]" if fin.any() else ""))
        tmask = P.mask_dict(row["mask_b"], row["mask_i"])["action_type_mask"][0].cpu().numpy().astype(int).tolist()
        path = Path(run_dir) / f"guard_{global_step}_{t}_{i}.npz"
        np.savez_compressed(path, lane=i, eager_type=int(o["a_type"][0]), eager_value=float(o["value"][0]),
                            type_mask=np.array(tmask), **{k: v.cpu().numpy() for k, v in row.items()},
                            **{f"cap_{k}": v for k, v in caps.items()})
        log(f"[guard] eager re-run of lane {i}: type {int(o['a_type'][0])} value {float(o['value'][0]):.4g} | {desc('head')} | "
            f"{desc('skip')} | {desc('skip_in')} | legal types {[k for k, x in enumerate(tmask) if x]} | saved {path.name}")
    except Exception as e2:  # noqa: BLE001
        try:
            log(f"[guard] could not explain the row: {e2!r}")
        except Exception:  # noqa: BLE001
            pass


def dump_step_failure(exc, run_dir, global_step, t, arrays, actor, ipn, log):
    """A rejected env step (IllegalActionError ...): keep, for the lane the error names, the rows the
    policy acted on (the actor's device copy), the rows the env holds now, and the action sent, and
    say whether the two sets of rows are equal. Equal = the policy chose an illegal action on the
    true state (a numerical fault); different = it acted on rows that were not this state (a stale
    copy). Crash analysis only: never raises, the caller re-raises the original error."""
    try:
        import re
        m = re.search(r"env (\d+)", str(exc))
        if not m:
            return
        i = int(m.group(1))
        host = {k: np.array(arrays[k][i]) for k in PACKED_KEYS}
        dev = {k: actor.dev[k][i].detach().cpu().numpy() for k in PACKED_KEYS}
        same = {k: bool(np.array_equal(host[k], dev[k])) for k in PACKED_KEYS}
        finite = bool(np.isfinite(dev["obs_f"].astype(np.float64)).all())
        path = Path(run_dir) / f"step_failure_{global_step}_{t}.npz"
        np.savez_compressed(path, lane=i, action=np.array(ipn[i]), error=str(exc),
                            **{f"host_{k}": v for k, v in host.items()}, **{f"dev_{k}": v for k, v in dev.items()})
        log(f"[step failure] {exc} | lane {i} action {np.array(ipn[i]).tolist()} | rows the policy saw equal the env's rows: "
            f"{same} | the policy's float row is finite: {finite} | saved {path.name}")
    except Exception as e2:  # noqa: BLE001
        try:
            log(f"[step failure] could not save the diagnosis: {e2!r}")
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------
# acting
# --------------------------------------------------------------------------

class PackedActor:
    """policy.act replayed from CUDA graphs over the packed device buffers.

    `host` are the pinned tensors the env writes into. load() issues the four
    async H2D copies; the caller must sync (the action D2H does) before the env
    overwrites the host buffers again.

    Row split: the graphs run the subset head's window rows (slots 8..) only for
    `ext` gathered rows holding more than 8 cards; a step with more such rows
    than that replays dense-head graphs (`policy.BalatroPolicy.ext_rows`),
    captured lazily the first time a bucket needs one (Painted Deck / Paint Brush
    mixes; a Red run never captures them).
    """

    def __init__(self, policy, host: dict, device, amp_dtype, greedy=False,
                 buckets=None, use_graph=True):
        self.policy, self.host, self.device = policy, host, device
        self.amp_dtype, self.greedy = amp_dtype, greedy
        self.buckets = tuple(sorted(policy.k_buckets if buckets is None else buckets))
        self.dev = {k: torch.empty_like(host[k], device=device) for k in PACKED_KEYS}
        self.use_graph = use_graph and device.type == "cuda"
        self.ext = pick_ext(0, host["obs_f"].shape[0])
        self.graphs: dict[int, tuple] = {}
        self.dense_graphs: dict[int, tuple] = {}
        self.n_dense_steps = 0
        if self.use_graph:
            self.load()
            torch.cuda.synchronize()
            self._pool = torch.cuda.graph_pool_handle()
            for k in self.buckets:
                self.graphs[k] = self._capture(k)

    def load(self):
        for k in PACKED_KEYS:
            self.dev[k].copy_(self.host[k], non_blocking=True)

    def _run(self, k, ext=-1):
        obs = P.obs_dict(self.dev["obs_f"], self.dev["obs_i"])
        masks = P.mask_dict(self.dev["mask_b"], self.dev["mask_i"])
        with torch.autocast(self.device.type, dtype=self.amp_dtype,
                            enabled=self.amp_dtype is not None, cache_enabled=False), \
                self.policy.with_ext(self.ext if ext == -1 else ext):
            return self.policy.act_packed(obs, masks, self.greedy,
                                          k_tokens=None if k >= self.policy.n_tokens else k)

    def _capture(self, k, ext=-1):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                self._run(k, ext)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, pool=self._pool), torch.no_grad():
            ip, fp = self._run(k, ext)
        return g, ip, fp

    @torch.no_grad()
    def act(self, max_tokens: int, n_needy: int = 0):
        """-> (ipack [N, IP_COLS] int64, fpack [N, 3] f32) on device. With graphs
        these are static buffers overwritten by the next call. `n_needy`: rows
        of this step holding more than 8 hand cards (`needy_count_np`)."""
        k = next(b for b in self.buckets if b >= pick_k(max_tokens, self.policy.k_buckets))
        if self.ext is not None and n_needy > self.ext:
            self.n_dense_steps += 1
            if self.use_graph:                     # dense-head graph, captured on first use
                if k not in self.dense_graphs:
                    self.dense_graphs[k] = self._capture(k, None)
                g, ip, fp = self.dense_graphs[k]
                g.replay()
                return ip, fp
            return self._run(k, ext=None)
        if self.use_graph:
            g, ip, fp = self.graphs[k]
            g.replay()
            return ip, fp
        return self._run(k)


# --------------------------------------------------------------------------
# bookkeeping
# --------------------------------------------------------------------------

# Env keys that shape TRAINING only: the periodic eval strips them, so it runs on the
# plain fixed-stake / fixed-deck / fixed-goal panel (a fixed `goal_ante` stays).
TRAIN_ONLY_ENV_KEYS = ("stake_mix", "deck_mix", "goal_ante_mix", "start_kit", "wall_starts",
                       "build_goal", "build_goal_mix", "build_goal_switch", "reward_type_play")
BUILD_KEYS = ("build_goal", "build_goal_mix", "build_goal_switch")
BUILD_NAMES = list(be.env_spec().get("BUILD_GOALS") or ["none"])
HAND_TYPE_NAMES = BUILD_NAMES[1:]          # HAND_TYPES order (code k = HAND_TYPE_NAMES[k - 1])


def goal_reached(arrays, i) -> bool:
    """The finished episode `i` reached its goal (the boss of its goal ante fell). At the default
    goal 8 this is the old `final_won`; with a goal other than 8 `final_won` is the engine's own
    ante-8 win and says nothing about the goal."""
    return bool(arrays["final_goal_reached" if "final_goal_reached" in arrays else "final_won"][i] > 0)


def restart_of(arrays, i) -> int:
    """Wall starts (docs/WALL_STARTS.md): the ante the finished episode `i` was restored at, 0 for a
    full game (always 0 without the `wall_starts` env key, or with an engine build that predates it)."""
    return int(arrays["final_restart"][i]) if "final_restart" in arrays else 0


def build_of(arrays, i):
    """Build goals (docs/BUILD_GOALS.md): (start goal, end goal, goal changes, plays, plays of the goal's
    type) of the finished episode `i` (goal codes, 0 = none); None with an engine build that predates
    the outputs."""
    if "final_build" not in arrays:
        return None
    return (int(arrays["final_build"][i]), int(arrays["final_build_end"][i]),
            int(arrays["final_build_switches"][i]), int(arrays["final_plays"][i]),
            int(arrays["final_build_plays"][i]))


def plain_episode(arrays, i) -> bool:
    """The finished episode `i` is a plain game (call it only with the build keys on): it counts in the
    episode means, progress.csv, the seed pool and the stake / goal / kit lines. Plain = the env's
    `final_build_plain`: start goal none and no redraw to a goal up to the goal ante, decided from the
    seed at reset. NOT "the goal never changed": with `build_goal_switch` that keeps a none-start game
    only while it has not reached the ante of its first switch, so lost (short) games stay plain more
    often than won ones and the means are biased down (v6a at Gold, switch 0.15, half none: a win rate
    of 0.140 would read 0.097). A post-win switch (endless antes) leaves a plain game plain."""
    if "final_build_plain" in arrays:
        return bool(arrays["final_build_plain"][i])
    b = build_of(arrays, i)
    return b is None or (b[0] == 0 and b[1] == 0 and b[2] == 0)


class EpisodeStats:
    """Means over the latest finished FULL games (`q`); wall-start restarts are kept apart in `rq`
    (same fields plus the stake and the ante the restart began at). With `build_on`, every full game
    is also recorded in `bq` (start goal, end goal, goal changes, stake, won, final ante, plays, plays
    of the goal type) and only the episodes that never had a goal enter `q`."""

    def __init__(self, n: int, maxlen: int = 2000, build_on: bool = False):
        self.blinds = np.zeros(n, dtype=np.int64)
        self.rets = np.zeros(n, dtype=np.float64)
        self.lens = np.zeros(n, dtype=np.int64)
        self.q = {k: deque(maxlen=maxlen) for k in ("ante", "win", "blinds", "len", "ret", "trunc")}
        self.n_episodes = 0
        # restarted episodes: (stake, start ante, won, final ante, return); and the latest episode
        # ends as 1 = restart / 0 = full game, for the restart share
        self.rq: deque = deque(maxlen=maxlen)
        self.kind: deque = deque(maxlen=4 * maxlen)
        self.n_restarts = 0
        self.build_on = bool(build_on)
        self.bq: deque = deque(maxlen=4 * maxlen)
        self.n_goal_eps = 0

    def step(self, arrays, exclude: np.ndarray | None = None) -> np.ndarray:
        """`exclude[i]` (same-luck replay, docs/SAME_LUCK.md): the episode lane i just finished is a study
        play 2..K or a demonstration; its counters are reset and nothing is recorded."""
        self.rets += arrays["reward"]
        self.lens += 1
        self.blinds += arrays["blind_cleared"] > 0
        done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
        for i in np.nonzero(done)[0]:
            r0 = restart_of(arrays, i)
            if exclude is not None and exclude[i]:
                pass
            elif r0 > 0:
                self.n_restarts += 1
                self.kind.append(1)
                self.rq.append((int(arrays["final_stake"][i]), r0, float(goal_reached(arrays, i)),
                                int(arrays["final_ante"][i]), float(self.rets[i])))
            elif self.build_on and not plain_episode(arrays, i):
                # a build-goal episode: [builds] lines only
                self.n_goal_eps += 1
                self.kind.append(0)
                self._build_rec(arrays, i)
            else:
                if self.build_on:
                    self._build_rec(arrays, i)
                self.n_episodes += 1
                self.kind.append(0)
                self.q["ante"].append(int(arrays["final_ante"][i]))
                self.q["win"].append(float(goal_reached(arrays, i)))
                self.q["trunc"].append(float(arrays["truncated"][i] > 0))
                self.q["blinds"].append(int(self.blinds[i]))
                self.q["len"].append(int(self.lens[i]))
                self.q["ret"].append(float(self.rets[i]))
            self.blinds[i] = 0
            self.rets[i] = 0.0
            self.lens[i] = 0
        return done

    def _build_rec(self, arrays, i):
        b = build_of(arrays, i) or (0, 0, 0, 0, 0)
        self.bq.append((b[0], b[1], b[2], int(arrays["final_stake"][i]), float(goal_reached(arrays, i)),
                        int(arrays["final_ante"][i]), b[3], b[4]))

    def means(self) -> dict:
        return {k: (float(np.mean(v)) if v else 0.0) for k, v in self.q.items()}


def build_lines(stats: EpisodeStats, none_types: np.ndarray | None = None) -> list[str]:
    """`[builds]` log lines: per START goal, its share of the latest full-game ends, the win rate overall
    and at stakes 1-4 / 5-8, the mean final ante and the share of plays that were of the goal's type
    (with switching: of the goal active at that play); for `none` the most played hand type and its
    share (`none_types`: summed type counts of the latest plain episodes). Then the episodes whose goal
    changed during the run."""
    bq = list(stats.bq)
    if not bq:
        return []
    n = len(bq)

    def win(sel):
        return f"{np.mean([x[4] for x in sel]):.3f} (n {len(sel)})" if sel else "- (n 0)"
    out = [f"[builds] last {n} full-game ends: " + " ".join(
        f"{BUILD_NAMES[g]} {sum(1 for x in bq if x[0] == g) / n:.3f}" for g in sorted({x[0] for x in bq}))
        + f" | goal changed in {sum(1 for x in bq if x[2] > 0) / n:.3f}"]
    for g in sorted({x[0] for x in bq}):
        sel = [x for x in bq if x[0] == g]
        plays = sum(x[6] for x in sel)
        if g == 0:
            if none_types is not None and none_types.sum() > 0:
                t = int(np.argmax(none_types))
                extra = f"top type {HAND_TYPE_NAMES[t]} {none_types[t] / none_types.sum():.3f}"
            else:
                extra = "top type -"
        else:
            extra = f"goal plays {sum(x[7] for x in sel) / max(plays, 1):.3f}"
        out.append(f"[builds] {BUILD_NAMES[g]}: share {len(sel) / n:.3f} win {win(sel)} | s1-4 "
                   f"{win([x for x in sel if x[3] <= 4])} | s5-8 {win([x for x in sel if x[3] >= 5])} | "
                   f"ante {np.mean([x[5] for x in sel]):.2f} | {extra}")
    sw = [x for x in bq if x[2] > 0]
    if sw:
        out.append("[builds] goal changed during the run, by end goal: " + " | ".join(
            f"{BUILD_NAMES[g]} win {win([x for x in sw if x[1] == g])}" for g in sorted({x[1] for x in sw})))
    return out


TYPE_WINDOW = 500      # episodes behind the `[types]` line (the buffer behind it holds 2,000)


def type_line(types: np.ndarray, n_eps: int) -> str:
    """`[types]` log line (env key `reward_type_play`, engine-py/README.md): the share of the plays of the
    latest finished episodes per scored hand type (the counters include the plays a boss rejected), the
    four most played types, the Flush and Pair shares apart, and the mean plays per episode (window: `TYPE_WINDOW`)."""
    tot = int(types.sum())
    if tot <= 0:
        return "[types] no plays yet"
    order = np.argsort(-types)[:4]
    top = " ".join(f"{HAND_TYPE_NAMES[t]} {types[t] / tot:.3f}" for t in order if types[t] > 0)
    ix = {n: HAND_TYPE_NAMES.index(n) for n in ("flush", "pair")}
    return (f"[types] last {n_eps} episodes, {tot / max(n_eps, 1):.1f} plays each | flush {types[ix['flush']] / tot:.3f} "
            f"pair {types[ix['pair']] / tot:.3f} | top: {top}")


def goal_line(hist) -> str:
    """`[goals]` log line: per goal ante G, the share of the latest episodes, the rate at which
    the boss of ante G fell and the mean final ante."""
    n = len(hist)
    parts = []
    for g in sorted({h[0] for h in hist}):
        h = [x for x in hist if x[0] == g]
        parts.append(f"G{g} share {len(h) / n:.3f} reached {np.mean([x[1] for x in h]):.3f} "
                     f"ante {np.mean([x[2] for x in h]):.2f} (n {len(h)})")
    return "[goals] " + " | ".join(parts)


def restart_lines(stats: EpisodeStats, wall: dict | None, rows: tuple | None) -> list[str]:
    """`[restarts]` log lines (wall starts): the share of the latest episode ends that were restarts,
    their win rate and mean final ante by stake and by the ante they started from, the ring, and the
    share of collected rows at the hard stakes' late antes."""
    rq, kind = list(stats.rq), list(stats.kind)
    share = float(np.mean(kind)) if kind else 0.0
    out = [f"[restarts] share {share:.3f} of the last {len(kind)} episode ends | restarts {stats.n_restarts:,} "
           f"full games {stats.n_episodes:,}"
           + (f" | ring {wall['size']}/{wall['cap']} taken {wall['taken']:,} restored {wall['restored']:,}"
              if wall else "")]

    def part(name, sel):
        if not sel:
            return f"{name} -"
        return (f"{name} win {np.mean([x[2] for x in sel]):.3f} ante {np.mean([x[3] for x in sel]):.2f} "
                f"(n {len(sel)})")
    if rq:
        out.append("[restarts] by stake: " + " | ".join(
            part(f"s{s}", [x for x in rq if x[0] == s]) for s in sorted({x[0] for x in rq})))
        out.append("[restarts] by start ante: " + " | ".join(
            part(f"a{a}", [x for x in rq if x[1] == a]) for a in sorted({x[1] for x in rq})))
    if rows is not None:
        n, late, rest = rows
        out.append(f"[restarts] rows since the last line: {n:,}; stakes 6-8 at antes 5-8 {late / max(n, 1):.3f}, "
                   f"Gold antes 5-8 {rest[0] / max(n, 1):.3f}, inside restarts {rest[1] / max(n, 1):.3f}")
    return out


class PvAnneal:
    """--pv-prior-anneal: the play head's score-preview weight (`pv_play_skip.weight[0, PP_DELTA_BEST]`,
    the "log-score below the best play" skip connection that --pv-prior initialises) goes linearly
    from its value at the start of the anneal to 0 over `steps` env steps, then stays at 0; its
    gradient is frozen throughout.

    The weight is one element of a Parameter that every forward reads from its storage, including the
    replays of the captured CUDA graphs (acting and `--graph-update`): it is written IN PLACE (same
    tensor, same storage, `data_ptr` unchanged), never rebuilt and never a Python constant, so a replay
    sees the new value. Its gradient element is zeroed in the persistent `p.grad` buffer before
    clipping, its Adam moments are zeroed, and after every optimizer step (and the EMA update) the
    raw and the averaged copy are set to the schedule, so no optimizer drift survives."""

    def __init__(self, policy, steps: int, start_step: int, from_value: float | None = None,
                 ema: list | None = None, ema_params: list | None = None, optim=None):
        from policy import PP_DELTA_BEST
        if not hasattr(policy, "pv_play_skip"):
            raise SystemExit("--pv-prior-anneal needs an obs-v4 / revision-5 net (no pv_play_skip)")
        self.w = policy.pv_play_skip.weight
        self.idx = (0, PP_DELTA_BEST)
        self.steps, self.start = int(steps), int(start_step)
        self.from_value = float(self.w.detach()[self.idx]) if from_value is None else float(from_value)
        self.ema_w = None
        if ema is not None and ema_params is not None:
            k = next(j for j, p in enumerate(ema_params) if p is self.w)
            self.ema_w = ema[k]
        self.optim = optim
        self.ptr = self.w.data_ptr()

    def value(self, step: int) -> float:
        frac = min(1.0, max(0.0, (step - self.start) / max(self.steps, 1)))
        return self.from_value * (1.0 - frac)

    @torch.no_grad()
    def apply(self, step: int) -> float:
        v = self.value(step)
        self.w[self.idx] = v
        if self.ema_w is not None:
            self.ema_w[self.idx] = v
        assert self.w.data_ptr() == self.ptr, "the preview weight was reallocated (a graph would not see it)"
        return v

    @torch.no_grad()
    def freeze_grad(self):
        if self.w.grad is not None:
            self.w.grad[self.idx] = 0.0

    @torch.no_grad()
    def after_optim_step(self, step: int) -> float:
        if self.optim is not None:
            st = self.optim.state.get(self.w, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st:
                    st[key][self.idx] = 0.0
        return self.apply(step)

    def state(self) -> dict:
        return {"from": self.from_value, "start": self.start, "steps": self.steps}


class SeedPool:
    """Hard-seed replay (the run5 recipe): seeds of recently LOST episodes are
    re-served on a fraction of auto-resets. Eval panels never enter (their
    seeds are literal strings the auto counter cannot produce)."""

    def __init__(self, capacity: int, ante_thresh: int):
        self.pool: deque[str] = deque(maxlen=capacity)
        self.ante_thresh = ante_thresh

    def add(self, seed: str, won: bool, final_ante: int, truncated: bool):
        if (not won) and (not truncated) and final_ante < self.ante_thresh:
            self.pool.append(seed)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

# Training-only env keys: the periodic DEV evaluation never uses them (a panel is
# always real starts, whatever the training environment mixes in).

def eval_env_extra(env_extra: dict) -> dict:
    """The env config of the periodic evaluation: the training config without the
    keys that make an episode something other than a real start."""
    return {k: v for k, v in env_extra.items() if k not in TRAIN_ONLY_ENV_KEYS}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    g = ap.add_argument_group("run")
    g.add_argument("--run-dir", required=True)
    g.add_argument("--total-steps", type=int, default=1_000_000_000)
    g.add_argument("--resume", default="", help="checkpoint with optimizer state")
    g.add_argument("--init-model", default="", help="warm-start weights only")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default="cuda")
    g = ap.add_argument_group("env")
    g.add_argument("--n-envs", type=int, default=512)
    g.add_argument("--rollout-len", type=int, default=128)
    g.add_argument("--threads", type=int, default=8, help="rayon threads for the env pool")
    g.add_argument("--stake", type=int, default=1)
    g.add_argument("--deck", default="")
    g.add_argument("--unlock-mode", default="random", choices=["fresh", "full", "random"])
    g.add_argument("--endless", action="store_true")
    g.add_argument("--step-penalty", type=float, default=0.0)
    g.add_argument("--obs-version", type=int, default=3, choices=[3, 4, 5],
                   help="4 = observation v4 (score preview, stickers, hidden joker state, "
                        "leak closure, skip mask, move budget); the net gets the v4 branches. "
                        "5 = env revision 5 (v4 plus tier-2 vouchers and discovered tags in the "
                        "unlock sampling, a boss-reroll action, the post-boss shop's next boss and "
                        "tags, Orbital / shop-card / To Do / Hiker / discard-pile information, "
                        "the Psychic and Aura masks of the real game; the reach action over every hand "
                        "card and the 32 / 24 / 16 / 8 capacities; the engine's best card order and "
                        "Death's click order); the net gets the r5 branches, the 93-slot token "
                        "layout and 19 action types")
    g.add_argument("--no-preview", action="store_true",
                   help="obs v4 with the score-preview columns zeroed (control arm)")
    g.add_argument("--env-json", default="",
                   help="extra env config as JSON. Training-only keys (stake_mix, deck_mix, goal_ante_mix, "
                        "start_kit, wall_starts) are left out of the periodic evaluation. wall_starts "
                        "(docs/WALL_STARTS.md), e.g. {\"wall_starts\": {\"prob\": 0.3, \"stakes\": [6, 7, 8], "
                        "\"antes\": [4, 7], \"take\": 0.25, \"cap\": 4096, \"resample\": true}}: a share of "
                        "auto-resets restarts from the net's own states at the first blind of those antes, the "
                        "hidden future redrawn; restarted episodes are logged apart ([restarts] lines) and never "
                        "enter the stake lines, the episode means or the seed pool. Use it with --curr-prob 0. "
                        "Build goals (docs/BUILD_GOALS.md), e.g. {\"build_goal_mix\": {\"none\": 0.5, \"flush\": 0.25, "
                        "\"two_pair\": 0.25}, \"build_goal_switch\": 0.15}: a per-episode hand-type goal enforced by "
                        "the play mask and told to the net (the net gets the zero-initialised build branch); goal "
                        "episodes are logged in [builds] lines and never enter the episode means, the seed pool or "
                        "the stake / goal / kit lines; the periodic evaluation runs without a goal")
    g.add_argument("--descriptors", action="store_true",
                   help="give the net the engine-derived descriptor tables (what each joker, "
                        "consumable, voucher, pack and boss does; docs/DESCRIPTORS.md) through "
                        "a zero-initialised additive branch")
    g.add_argument("--type-skip", action="store_true",
                   help="give the net the type skip connection (docs/TYPE_SKIP.md): a small MLP from the "
                        "global observation vector added to the action-type logits, last layer zero-"
                        "initialised (a start checkpoint without it keeps its function). A checkpoint that "
                        "has the branch always gets it")
    g = ap.add_argument_group("net")
    g.add_argument("--d-model", type=int, default=256)
    g.add_argument("--n-layers", type=int, default=4)
    g.add_argument("--n-heads", type=int, default=8)
    g.add_argument("--d-ff", type=int, default=1024)
    g.add_argument("--d-trunk", type=int, default=1024)
    g.add_argument("--pv-prior", type=float, default=0.0,
                   help="obs v4: initial preview skip weight on 'log-score below best' "
                        "(plays; 0 = learned from scratch; 32 = 2 logits per halving)")
    g.add_argument("--pv-prior-discard", type=float, default=0.0,
                   help="obs v4: same for discards (best play left in the kept cards)")
    g.add_argument("--pv-prior-anneal", type=int, default=0,
                   help="> 0: the play head's preview weight (the --pv-prior skip weight, as loaded from "
                        "the checkpoint) goes linearly to 0 over this many env steps from the start of "
                        "the run, then stays at 0; its gradient is frozen (docs/WALL_STARTS.md). Kept "
                        "across --resume")
    g = ap.add_argument_group("ppo")
    g.add_argument("--batch", type=int, default=8192, help="effective minibatch (one optimizer step)")
    g.add_argument("--micro-batch", type=int, default=2048, help="max samples per backward pass")
    g.add_argument("--n-epochs", type=int, default=1)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--lr-final-frac", type=float, default=0.1)
    g.add_argument("--lr-warmup-steps", type=int, default=2_000_000)
    g.add_argument("--lr-horizon", type=int, default=0, help="steps over which lr decays (0 = total-steps)")
    g.add_argument("--gamma", type=float, default=0.999)
    g.add_argument("--gae-lambda", type=float, default=0.95)
    g.add_argument("--clip-coef", type=float, default=0.2)
    g.add_argument("--ent-coef", type=float, default=0.01)
    g.add_argument("--vf-coef", type=float, default=0.5)
    g.add_argument("--max-grad-norm", type=float, default=0.5)
    g.add_argument("--target-kl", type=float, default=0.0, help=">0: stop the update when exceeded")
    g.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    g.add_argument("--no-graph", action="store_true", help="disable CUDA-graph acting")
    g.add_argument("--grad-checkpoint", action="store_true", help="less VRAM, ~12%% slower update")
    g.add_argument("--graph-update", action="store_true",
                   help="replay the PPO micro-batches (forward+backward) from CUDA graphs, one "
                        "per K bucket and padded row count; the same optimisation step, much "
                        "less dispatch overhead (see docs/GRAPH_UPDATE.md). Falls back to eager "
                        "on any capture/replay failure; incompatible with --grad-checkpoint")
    g.add_argument("--graph-mode", default="manual", choices=["manual", "callable"],
                   help="manual: forward+backward+grad accumulation in one graph per size, "
                        "all sharing one memory pool; callable: torch.cuda.make_graphed_callables "
                        "(no memory sharing between buckets: use with --graph-buckets 16,24)")
    g.add_argument("--graph-buckets", default="16,24,32,45",
                   help="K buckets that get graphs (the others run eagerly)")
    g.add_argument("--graph-rungs", type=int, default=4,
                   help="manual mode: graph sizes per bucket (R/rungs steps); a chunk replays "
                        "the smallest graph that holds it, the rest is zero-weight padding")
    g = ap.add_argument_group("curriculum")
    g.add_argument("--curr-prob", type=float, default=0.3)
    g.add_argument("--curr-buffer", type=int, default=8000)
    g.add_argument("--curr-ante-thresh", type=int, default=8)
    g.add_argument("--curr-refresh", type=int, default=20, help="updates between pool refreshes")
    g.add_argument("--curr-min", type=int, default=50)
    g = ap.add_argument_group("same-luck replay (docs/SAME_LUCK.md)")
    g.add_argument("--same-luck", action="store_true",
                   help="a share of the auto-resets become study plays: a fresh game's start is snapshotted "
                        "and the same world is played --sl-plays times in total; when the best play beats the "
                        "mean of the others by --sl-margin it is replayed once with its actions forced, and "
                        "those rows get the advantage --sl-demo-adv in the update. Plays 2..K and the "
                        "replays stay out of every statistic. Not checkpointed (starts empty on a resume)")
    g.add_argument("--sl-share", type=float, default=0.5, help="share of auto-resets that are study plays")
    g.add_argument("--sl-plays", type=int, default=6, help="plays per study seed (K, the fresh game included)")
    g.add_argument("--sl-margin", type=float, default=0.5,
                   help="best G minus the mean G of the other plays (undiscounted paid return) needed to "
                        "demonstrate the best play")
    g.add_argument("--sl-demo-share", type=float, default=0.10, help="max share of lanes replaying a demonstration")
    g.add_argument("--sl-demo-adv", type=float, default=1.0,
                   help="advantage of a demonstration row (after the batch normalisation)")
    g.add_argument("--sl-max-steps", type=int, default=3000, help="a longer play is never demonstrated")
    g.add_argument("--sl-min-stake", type=int, default=0,
                   help="a fresh game becomes a new study seed only if its stake is at least this (0 = any); "
                        "a lower-stake game is played as an ordinary game")
    g.add_argument("--sl-contrast", type=float, default=0.0,
                   help="A > 0: with each demonstration of a seed's best play, also replay one of its lowest-G "
                        "plays (strictly below the best, uniform among ties) with its actions forced; those rows "
                        "get the advantage -A (0 = off)")
    g.add_argument("--sl-debug", action="store_true", help=argparse.SUPPRESS)  # tests: full-row hashes, CSVs
    g = ap.add_argument_group("eval / checkpoints")
    g.add_argument("--eval-every", type=int, default=5_000_000)
    g.add_argument("--eval-at-start", action="store_true")
    g.add_argument("--eval-panel", default="DEV")
    g.add_argument("--eval-n", type=int, default=500)
    g.add_argument("--eval-guard-moves", type=int, default=2)
    g.add_argument("--eval-stakes", default="",
                   help="comma list of stakes to evaluate at (default: --stake); each is a "
                        "fixed-stake panel on --deck, whatever stake_mix / deck_mix training uses")
    g.add_argument("--ema-decay", type=float, default=0.0,
                   help="EMA of the weights over optimizer steps (0 = off). Evals, best.pt and "
                        "the model_*M.pt snapshots then use the averaged weights; the raw weights "
                        "keep training and are what latest.pt resumes from")
    g.add_argument("--snap-every", type=int, default=50_000_000, help="model-only snapshots")
    g.add_argument("--ckpt-minutes", type=float, default=10.0,
                   help="overwrite latest.pt (with Adam state) at least this often")
    g = ap.add_argument_group("machine")
    g.add_argument("--priority", default="below", choices=["below", "normal"],
                   help="process priority. 'below' keeps the desktop responsive but starves the "
                        "env threads when other CPU jobs run at normal priority")
    g.add_argument("--min-ram-gb", type=float, default=2.0)
    g.add_argument("--min-commit-gb", type=float, default=3.0,
                   help="pause while system commit headroom is below this")
    g.add_argument("--need-commit-gb", type=float, default=10.0,
                   help="refuse to start unless this much commit is free (a d256 "
                        "trainer at micro-batch 2048 commits ~9 GB on Windows)")
    g.add_argument("--yield-commit-gb", type=float, default=2.5,
                   help="when system commit headroom drops below this at an update "
                        "boundary, checkpoint and EXIT (code 75) so the memory is "
                        "actually released; --supervise relaunches when it is back")
    g.add_argument("--supervise", action="store_true",
                   help="run as a supervisor: (re)launch the trainer whenever "
                        "--need-commit-gb is free, resuming from latest.pt")
    g.add_argument("--supervise-poll-s", type=float, default=60.0)
    g.add_argument("--max-restarts", type=int, default=5,
                   help="supervisor: restarts from latest.pt after a crash before giving up")
    g.add_argument("--min-vram-mb", type=float, default=0.0)
    g.add_argument("--vram-fraction", type=float, default=0.0, help=">0: cap this process's share of VRAM")
    return ap


def _ckpt_has_build(path: str, prefix: str = "build_") -> bool:
    """The checkpoint at `path` (empty = none) holds the build-goal branch (`build_*` weights), or
    with `prefix` "type_skip." the type skip connection."""
    if not path:
        return False
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    return any(k.removeprefix("_orig_mod.").startswith(prefix) for k in sd)


def update_data(st: dict, st_ip, st_fp, adv, ret, demo=None):
    """The rollout as the updater's flat rows (row = t * N + n): -> (UpdateData, b_ret, b_val). The
    advantage is normalised over the valid rows of the whole rollout. `demo` (same-luck replay,
    docs/SAME_LUCK.md): bool [T * N] on the rollout's device, the demonstration rows; their advantage
    is replaced after the normalisation, so they are left out of its mean and std (their GAE comes from
    best-of-K lines and would shift the other rows' normalised advantages)."""
    b = {k: v.flatten(0, 1) for k, v in st.items()}
    b_ip = st_ip.flatten(0, 1)
    b_logp = st_fp[:, :, FP_LOGP].flatten()
    b_val = st_fp[:, :, FP_VALUE].flatten()
    b_ret = ret.flatten()
    b_valid = b_ip[:, IP_VALID].float()
    b_adv = adv.flatten()
    w_ = b_valid if demo is None else b_valid * (~demo).float()
    nv_ = w_.sum().clamp(min=1.0)
    a_mean = (b_adv * w_).sum() / nv_
    a_std = (((b_adv - a_mean) ** 2 * w_).sum() / nv_).sqrt()
    b_adv = (b_adv - a_mean) / (a_std + 1e-8)
    return GU.UpdateData.from_rollout(b, b_ip, b_logp, b_adv, b_ret, b_valid), b_ret, b_val


def lr_at(step: int, args) -> float:
    horizon = args.lr_horizon or args.total_steps
    frac = min(1.0, step / max(horizon, 1))
    lr = args.lr * (1.0 - (1.0 - args.lr_final_frac) * frac)
    if args.lr_warmup_steps > 0 and step < args.lr_warmup_steps:
        lr *= max(0.05, step / args.lr_warmup_steps)
    return lr


def main() -> int:
    args = build_parser().parse_args()
    # (0.75x: the supervisor already waited for the full amount; leave room for
    # the few seconds between its check and this one)
    if commit_free_gb() < 0.75 * args.need_commit_gb:
        print(f"not starting: only {commit_free_gb():.1f} GB of system commit is free, "
              f"need {0.75 * args.need_commit_gb:.1f} GB (see resguard.py). Free memory or lower "
              f"--micro-batch / --need-commit-gb.", flush=True)
        return EXIT_NO_MEMORY
    if args.priority == "below":
        lower_priority()
    torch.set_num_threads(2)
    run_dir = Path(args.run_dir).resolve()
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        print(msg, flush=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"run dir: {run_dir}")
    log(f"config: {json.dumps(vars(args))}")
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else None
    if args.vram_fraction > 0 and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)

    N, T = args.n_envs, args.rollout_len
    total = N * T

    # ---- policy / optimizer ------------------------------------------------
    desc = None
    if args.descriptors:
        if not hasattr(be, "desc_catalog"):
            raise SystemExit("--descriptors needs a balatro_env build that exports the "
                             "descriptor tables (desc_catalog / desc_blind)")
        desc = {"catalog": np.array(be.desc_catalog()[0]), "blind": np.array(be.desc_blind()[0])}
        log(f"descriptor tables: catalog {desc['catalog'].shape}, blind {desc['blind'].shape}")
    # Build goals: the net gets the build branch when the env config has a build key or the
    # checkpoint it starts from was trained with one.
    env_json = json.loads(args.env_json) if args.env_json else {}
    if args.same_luck and (env_json.get("wall_starts") or any(k in env_json for k in BUILD_KEYS)):
        raise SystemExit("--same-luck cannot run with wall_starts or the build-goal keys (docs/SAME_LUCK.md)")
    if not args.same_luck and (args.sl_contrast != 0 or args.sl_min_stake != 0):
        raise SystemExit("--sl-contrast and --sl-min-stake need --same-luck (docs/SAME_LUCK.md)")
    if args.sl_contrast < 0 or not 0 <= args.sl_min_stake <= 8:
        raise SystemExit("--sl-contrast must be >= 0 and --sl-min-stake in 0..8")
    build_on = any(env_json.get(k) is not None for k in ("build_goal", "build_goal_mix"))
    # the hand-type push (`reward_type_play`): per-type play counters, a `[types]` line (no build branch)
    types_on = bool(env_json.get("reward_type_play"))
    build_net = build_on or _ckpt_has_build(args.resume or args.init_model)
    # The type skip connection (docs/TYPE_SKIP.md): asked for, or in the start checkpoint.
    ts_ckpt = _ckpt_has_build(args.resume or args.init_model, "type_skip.")
    ts_net = bool(args.type_skip) or ts_ckpt
    policy = BalatroPolicy(d_model=args.d_model, n_layers=args.n_layers,
                           n_heads=args.n_heads, d_ff=args.d_ff,
                           d_trunk=args.d_trunk, obs_v4=args.obs_version >= 4,
                           obs_r5=args.obs_version == 5,
                           pv_prior=args.pv_prior,
                           pv_prior_discard=args.pv_prior_discard, desc=desc,
                           build_goals=build_net, **({"type_skip": True} if ts_net else {})).to(device)
    if build_net:
        log(f"build goals: env {json.dumps({k: env_json[k] for k in BUILD_KEYS if k in env_json})}; "
            f"the net reads the goal through its build branch")
    if ts_net:
        log("type skip connection: global vector -> action-type logits "
            + ("(from the start checkpoint)" if ts_ckpt else "(new, zero-initialised last layer)"))
    policy.grad_checkpoint = bool(args.grad_checkpoint)
    log(f"policy parameters: {count_params(policy):,}")
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5,
                             fused=device.type == "cuda")
    global_step = 0
    best_score = -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        from policy import adapt_state_dict
        if ts_net and not ts_ckpt:
            # --type-skip on a run saved without the branch: the branch's parameters are the last
            # ones of the net, so the saved Adam moments and EMA list keep their order; the
            # branch starts with no moments and its EMA at its initial value
            missing, unexpected = policy.load_state_dict(adapt_state_dict(ck["model"], policy), strict=False)
            assert not unexpected and missing and all(k.startswith("type_skip.") for k in missing), (missing, unexpected)
            log(f"type skip connection added on resume ({len(missing)} new tensors left at their initial values)")
        else:
            policy.load_state_dict(adapt_state_dict(ck["model"], policy))
        # moments only: keep this run's param-group settings (fused, eps, ...)
        osd = optim.state_dict()
        osd["state"] = ck["optim"]["state"]
        optim.load_state_dict(osd)
        global_step = int(ck.get("global_step", 0))
        best_score = float(ck.get("best_score", -1.0))
        log(f"resumed from {args.resume} @ {global_step:,}")
        if desc is not None and not torch.equal(policy.DESC_CAT.cpu(), torch.from_numpy(desc["catalog"])):
            log("note: the checkpoint's descriptor table differs from this engine build's; "
                "the checkpoint's table is kept (it is what the net was trained with)")
    elif args.init_model:
        ck = torch.load(args.init_model, map_location=device, weights_only=False)
        from policy import adapt_state_dict
        missing, unexpected = policy.load_state_dict(
            adapt_state_dict(ck["model"] if "model" in ck else ck, policy), strict=False)
        # new branches start at zero: the v4 / r5 additions, and with --descriptors the descriptor
        # branch (its output layers are zero-initialised and its tables are buffers of this build)
        bad = [k for k in missing if not k.startswith(("v4_", "pv_", "r5_", "desc_", "DESC_", "build_", "type_skip."))]
        assert not bad and not unexpected, (bad, unexpected)
        log(f"warm-started weights from {args.init_model} "
            f"({len(missing)} new tensors left at their initial values)")

    # ---- weight averaging ----------------------------------------------------
    ema_params = list(policy.parameters())
    ema, ema_n = None, 0
    if args.ema_decay > 0:
        ema = [p.detach().clone() for p in ema_params]
        if args.resume and "ema" in ck:
            for e, v in zip(ema, ck["ema"]):
                e.copy_(v.to(device))
            ema_n = int(ck.get("ema_n", 0))
        log(f"weight EMA: decay {args.ema_decay} ({ema_n} steps so far)")

    # ---- preview prior anneal (--pv-prior-anneal) -----------------------------
    anneal = None
    if args.pv_prior_anneal > 0:
        prev = ck.get("pv_anneal") if args.resume else None
        if prev:
            # a resumed run keeps its schedule (start value, start step, length)
            anneal = PvAnneal(policy, prev["steps"], prev["start"], prev["from"], ema, ema_params, optim)
        else:
            anneal = PvAnneal(policy, args.pv_prior_anneal, global_step, None, ema, ema_params, optim)
        v_now = anneal.after_optim_step(global_step)
        log(f"preview prior anneal: {anneal.from_value:g} -> 0 over {anneal.steps:,} env steps from step "
            f"{anneal.start:,}, gradient frozen (now {v_now:g}{', resumed schedule' if prev else ''})")

    @contextlib.contextmanager
    def averaged_weights():
        """Body runs with the EMA weights swapped in IN PLACE (the acting graphs
        keep pointing at the same tensors); the raw weights come back after."""
        if ema is None:
            yield
            return

        def swap():
            with torch.no_grad():
                for e, p_ in zip(ema, ema_params):
                    tmp = p_.detach().clone()
                    p_.copy_(e)
                    e.copy_(tmp)
        swap()
        try:
            yield
        finally:
            swap()

    # ---- env -----------------------------------------------------------------
    env_cfg = {"unlock_mode": args.unlock_mode, "stake": args.stake,
               "endless": args.endless, "step_penalty": args.step_penalty}
    if args.deck:
        env_cfg["deck"] = args.deck
    env_extra = {}
    if args.obs_version >= 4:
        env_extra["obs_version"] = args.obs_version
        if args.no_preview:
            env_extra["preview"] = False
    if args.env_json:
        env_extra.update(json.loads(args.env_json))
    if args.obs_version >= 5:
        # the joker-order search is part of the revision-5 problem: a net trained with it moves jokers in
        # ~60% of its actions and wins 0.68 instead of 0.89 without it (log 24.5). An explicit
        # {"auto_order": false} in --env-json still wins.
        env_extra.setdefault("auto_order", True)
    env_cfg.update(env_extra)
    vec = be.BalatroVecEnv(N, env_cfg, threads=args.threads)
    host, arrays = P.alloc_buffers(N)
    vec.bind_buffers(arrays)
    rng = random.Random(int.from_bytes(os.urandom(8), "little"))
    vec.reset_arrays([rng.getrandbits(31) for _ in range(N)])
    obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])

    actor = PackedActor(policy, host, device, amp_dtype, greedy=False,
                        use_graph=not args.no_graph)
    log(f"actor: {'CUDA graphs ' + str(actor.buckets) if actor.use_graph else 'eager'}")
    hp = GU.Hparams(clip_coef=args.clip_coef, ent_coef=args.ent_coef, vf_coef=args.vf_coef)
    updater = GU.PPOUpdater(
        policy, hp, amp_dtype, device,
        graph=args.graph_mode if args.graph_update else None,
        buckets=tuple(int(x) for x in args.graph_buckets.split(",")),
        rungs=args.graph_rungs, log=log)
    log(f"update: {'CUDA graphs (' + args.graph_mode + ')' if updater.active else 'eager'}")

    # ---- rollout storage (device, packed) -----------------------------------
    st = {k: torch.zeros((T,) + tuple(host[k].shape), dtype=host[k].dtype, device=device)
          for k in PACKED_KEYS}
    st_ip = torch.zeros((T, N, IP_COLS), dtype=torch.int64, device=device)
    st_fp = torch.zeros((T, N, 3), dtype=torch.float32, device=device)
    st_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
    st_done = torch.zeros((T, N), dtype=torch.float32, device=device)
    ip_host = torch.zeros((N, IP_COLS), dtype=torch.int64).pin_memory() \
        if device.type == "cuda" else torch.zeros((N, IP_COLS), dtype=torch.int64)
    rew_host = torch.from_numpy(arrays["reward"])
    done_np = np.zeros(N, dtype=np.float32)
    done_host = torch.from_numpy(done_np)

    stats = EpisodeStats(N, build_on=build_on)
    none_types: deque = deque(maxlen=2000)     # type counts of the latest plain episodes ([builds] none line)
    pool = SeedPool(args.curr_buffer, args.curr_ante_thresh)
    if args.resume and ck.get("pool"):
        pool.pool.extend(ck["pool"])
    stake_w = env_cfg.get("stake_mix") or None
    stake_hist: dict[int, deque] = {}
    # goal horizons: only logged when the env config carries a goal key
    goal_on = "goal_ante" in env_cfg or "goal_ante_mix" in env_cfg
    goal_hist: deque = deque(maxlen=4000)      # (goal, reached, final ante) of the latest episodes
    # start-kit bookkeeping: finished episodes labelled by the (seed-determined) kit
    kit_on = bool(env_cfg.get("start_kit"))
    kit_hist: dict[str, deque] = {"kit": deque(maxlen=2000), "plain": deque(maxlen=2000)}
    # wall starts: restarted episodes are kept apart (EpisodeStats.rq, [restarts] lines); rows counted
    # as [all, stakes 6-8 at antes 5-8, Gold antes 5-8, inside restarts] between two log lines
    wall_on = bool(env_cfg.get("wall_starts"))
    wall_rows = [0, 0, 0, 0]
    if wall_on:
        log(f"wall starts: {json.dumps(env_cfg['wall_starts'])}"
            + ("" if args.curr_prob == 0 else f" (note: the seed pool is on too, --curr-prob {args.curr_prob})"))
    # same-luck replay (docs/SAME_LUCK.md): never checkpointed, starts empty
    sl = None
    if args.same_luck:
        from same_luck import SameLuck
        sl = SameLuck(vec, N, T, share=args.sl_share, plays=args.sl_plays, margin=args.sl_margin,
                      demo_share=args.sl_demo_share, demo_adv=args.sl_demo_adv, max_steps=args.sl_max_steps,
                      seed=args.seed, log=log, debug=args.sl_debug, debug_dir=run_dir,
                      min_stake=args.sl_min_stake, contrast_adv=args.sl_contrast)
        log(f"same-luck replay: share {args.sl_share} plays {args.sl_plays} margin {args.sl_margin} demo lanes "
            f"{sl.D}/{N} demo advantage {args.sl_demo_adv} max steps {args.sl_max_steps}"
            + (f" min stake {args.sl_min_stake}" if args.sl_min_stake else "")
            + (f" contrast advantage -{args.sl_contrast}" if args.sl_contrast else "")
            + (" (state not checkpointed: starts empty after this resume)" if args.resume else ""))
    guard = Guard(min_ram_gb=args.min_ram_gb, min_vram_mb=args.min_vram_mb,
                  min_commit_gb=args.min_commit_gb)
    n_fallback = 0
    n_guard = 0
    type_mask_host = P.mask_dict(arrays["mask_b"], arrays["mask_i"])["action_type_mask"]   # host view, [N, types]
    lane_idx = np.arange(N)
    micro = min(args.micro_batch, args.batch)
    clean_updates = 0

    prog_csv = run_dir / "progress.csv"
    if not prog_csv.exists():
        with open(prog_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["update", "global_step", "wall_min", "sps", "sps_rollout", "t_act", "t_env",
                 "t_update", "loss_pi", "loss_v", "entropy", "approx_kl", "clipfrac",
                 "explained_var", "ep_ante", "ep_win", "ep_blinds", "ep_len", "ep_ret",
                 "ep_trunc", "episodes", "pool", "fallback", "lr", "micro", "ram_free_gb",
                 "commit_free_gb", "proc_commit_gb"])
    eval_csv = run_dir / "eval.csv"
    if not eval_csv.exists():
        with open(eval_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["global_step", "wall_min", "panel", "n", "win", "win_ci95", "mean_ante",
                 "mean_blinds", "mean_steps", "truncated", "eval_sec", "stake", "weights"])

    def save(name: str, with_optim: bool = True, averaged: bool = False):
        """averaged=True: a model-only file holding the EMA weights (what evals
        measured); with_optim=True: the raw weights plus everything a resume needs."""
        if averaged and ema is not None:
            with averaged_weights():
                sd = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        else:
            sd = policy.state_dict()
        d = {"model": sd, "global_step": global_step,
             "config": vars(args), "best_score": best_score}
        if anneal is not None:
            d["pv_anneal"] = anneal.state()
        if with_optim:
            d["optim"] = optim.state_dict()
            d["pool"] = list(pool.pool)
            if ema is not None:
                d["ema"] = [e.detach().clone() for e in ema]
                d["ema_n"] = ema_n
        tmp = run_dir / "checkpoints" / (name + ".tmp")
        torch.save(d, tmp)
        os.replace(tmp, run_dir / "checkpoints" / name)

    eval_hist: deque[float] = deque(maxlen=3)
    eval_seeds = evalkit.panel_seeds(args.eval_panel, args.eval_n)

    eval_stakes = [int(x) for x in args.eval_stakes.split(",") if x.strip()] or [args.stake]
    # DEV panels are always plain real starts: no stake / deck mixing, no start kit.
    eval_extra = eval_env_extra(env_extra)

    def eval_panel(stake: int, tag: str) -> dict:
        t0 = time.time()
        rows, _ = evalkit.run_panel(
            policy, eval_seeds, device=device, stake=stake,
            unlock=args.unlock_mode, deck=args.deck or None, greedy=True,
            guard_moves=args.eval_guard_moves, amp_dtype=amp_dtype,
            threads=args.threads, chunk=min(512, args.eval_n),
            env_extra=eval_extra or None)
        s = evalkit.summarize(rows)
        evalkit.write_rows(rows, run_dir / "eval_rows" / f"{args.eval_panel}_s{stake}_{tag}_{global_step}.csv")
        dt = time.time() - t0
        log(f"[eval @{global_step:,}] {args.eval_panel}-{s['n']} stake {stake} {tag}: win {s['win']:.4f} "
            f"+/- {s['win_ci95']:.4f} ante {s['mean_ante']:.3f} blinds {s['mean_blinds']:.2f} "
            f"trunc {s['truncated']} ({dt:.0f}s)")
        with open(eval_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [global_step, f"{(time.time() - t_start) / 60:.1f}", args.eval_panel, s["n"],
                 f"{s['win']:.4f}", f"{s['win_ci95']:.4f}", f"{s['mean_ante']:.4f}",
                 f"{s['mean_blinds']:.3f}", f"{s['mean_steps']:.1f}", s["truncated"], f"{dt:.1f}",
                 stake, tag])
        return s

    def do_eval():
        nonlocal best_score
        tag = "ema" if ema is not None else "raw"
        with averaged_weights():
            scores = [(lambda s: s["mean_ante"] + s["win"])(eval_panel(k, tag)) for k in eval_stakes]
        if ema is not None:
            eval_panel(eval_stakes[0], "raw")      # what the averaging buys, at the first stake
        # selection on the mean of the last 3 evals (single evals are noisy),
        # averaged over the evaluated stakes
        eval_hist.append(float(np.mean(scores)))
        score = float(np.mean(eval_hist))
        save("latest.pt")
        if len(eval_hist) == eval_hist.maxlen and score > best_score:
            best_score = score
            save("best.pt", with_optim=False, averaged=True)

    t_start = time.time()
    if args.eval_at_start and not (run_dir / "checkpoints" / "latest.pt").exists():
        do_eval()
    # Align to the schedule so a resume (yield / crash) does not postpone the
    # next eval or snapshot by up to a full interval.
    last_eval = (global_step // args.eval_every) * args.eval_every
    last_snap = (global_step // args.snap_every) * args.snap_every
    last_ckpt_t = time.time()
    update = 0
    log(f"N={N} T={T} samples/update={total:,} batch={args.batch} micro={micro} threads={args.threads} "
        f"ram_free={ram_free_gb():.1f}GB commit_free={commit_free_gb():.1f}GB gpu={gpu_stats()}")

    while global_step < args.total_steps:
        update += 1
        if update > 1 and commit_free_gb() < args.yield_commit_gb:
            # Someone else needs the memory. Pausing would keep our ~9 GB of
            # commit charged; exiting releases it. Episodes in flight are lost.
            save("latest.pt")
            log(f"[yield] system commit free {commit_free_gb():.1f} GB < {args.yield_commit_gb:.1f} GB: "
                f"checkpointed at {global_step:,} and exiting (code {EXIT_YIELD})")
            return EXIT_YIELD
        paused = guard.block_until_ok(log)
        lr_now = lr_at(global_step, args)
        for gq in optim.param_groups:
            gq["lr"] = lr_now
        if (args.curr_prob > 0 and update % args.curr_refresh == 0
                and len(pool.pool) >= args.curr_min):
            vec.set_curriculum(list(pool.pool), args.curr_prob)
            if sl is not None:
                sl.set_curriculum(pool.pool)

        # ---------------- rollout ----------------
        t_act = t_env = 0.0
        t_roll0 = time.perf_counter()
        if sl is not None:
            sl.begin_rollout()
        for t in range(T):
            ta = time.perf_counter()
            if wall_on:
                # where the rows of this rollout come from (the states the actions are taken in)
                lp = vec.lane_progress()
                hard_late = (lp["stake"] >= 6) & (lp["ante"] >= 5) & (lp["ante"] <= 8)
                wall_rows[0] += N
                wall_rows[1] += int(hard_late.sum())
                wall_rows[2] += int((hard_late & (lp["stake"] == 8)).sum())
                wall_rows[3] += int((lp["restart"] > 0).sum())
            max_tok = int(token_counts_np(obs_host).max())
            actor.load()
            ip, fp = actor.act(max_tok, needy_count_np(obs_host))
            for k in PACKED_KEYS:
                st[k][t].copy_(actor.dev[k])
            st_ip[t].copy_(ip)
            st_fp[t].copy_(fp)
            ip_host.copy_(ip)            # blocking D2H: also drains the async H2D copies
            ipn = ip_host.numpy()
            if sl is not None and sl.pre_step(t, ipn, arrays):
                st_ip[t].copy_(ip_host)  # a demonstration forced some lanes: store the forced actions
            # Guard (the development log 29.23): never send an action type that the env's own mask row (the
            # host buffer, the truth the env published for this state) forbids. Such a row means the
            # policy did not act on this state (a stale device copy) or produced garbage; the lane
            # then takes the env's fallback action, the row is marked invalid for the update, and
            # the event is counted and described instead of ending the run in an IllegalActionError.
            a_t = ipn[:, IP_TYPE]
            a_ok = a_t >= 0
            bad = a_ok & (type_mask_host[lane_idx, np.where(a_ok, a_t, 0)] == 0)
            if bad.any():
                for i in np.nonzero(bad)[0][:3]:
                    same = {k: bool(np.array_equal(np.asarray(arrays[k][i]), actor.dev[k][i].cpu().numpy())) for k in PACKED_KEYS}
                    log(f"[guard] step {global_step:,} t {t} lane {int(i)}: action type {int(a_t[i])} is illegal on the env's mask; "
                        f"rows the policy saw equal the env's rows: {same}; value {float(fp[i, 2]):.4g}; fallback taken")
                if n_guard < 12:
                    explain_guard_row(policy, actor, int(np.nonzero(bad)[0][0]), run_dir, global_step, t, log)
                n_guard += int(bad.sum())
                ipn[bad, IP_TYPE] = -1
                ipn[bad, IP_VALID] = 0
                st_ip[t].copy_(ip_host)
            te = time.perf_counter()
            t_act += te - ta
            try:
                n_fin = vec.step_arrays(
                    np.ascontiguousarray(ipn[:, IP_TYPE]), np.ascontiguousarray(ipn[:, IP_SUB]),
                    np.ascontiguousarray(ipn[:, IP_PTR]),
                    np.ascontiguousarray(ipn[:, IP_TGT:IP_TGT + MAX_TGT]),
                    np.ascontiguousarray(ipn[:, IP_NTGT]))
            except Exception as exc:
                dump_step_failure(exc, run_dir, global_step, t, arrays, actor, ipn, log)
                raise
            n_fallback += int(arrays["fallback"].sum())
            done = stats.step(arrays) if sl is None else stats.step(arrays, sl.excl)
            fin = ()
            if n_fin:
                type_rows = vec.finished_type_plays() if (build_on or types_on) else None
                fin = vec.take_finished()
                for i, seed_played, _reset in fin:
                    if sl is not None and sl.excl[i]:
                        # a same-luck replay (study play 2..K or a demonstration): no statistic
                        continue
                    if restart_of(arrays, i) > 0:
                        # a wall-start restart: counted in stats.rq / [restarts] only, never in the seed
                        # pool or the per-stake / goal / kit lines (its seed string is a world seed)
                        continue
                    if build_on and not plain_episode(arrays, i):
                        # a build-goal episode: [builds] lines only (EpisodeStats.bq)
                        continue
                    if type_rows is not None:
                        none_types.append(np.asarray(type_rows[i], dtype=np.int64))
                    pool.add(seed_played, goal_reached(arrays, i),
                             int(arrays["final_ante"][i]), bool(arrays["truncated"][i]))
                    if kit_on:
                        kit_hist["kit" if be.episode_kit(seed_played, env_cfg) is not None else "plain"].append(
                            (float(arrays["final_won"][i]), float(arrays["final_ante"][i])))
                    if stake_w is not None:
                        stake_hist.setdefault(be.mix_stake(seed_played, stake_w), deque(maxlen=2000)).append(
                            (float(goal_reached(arrays, i)), float(arrays["final_ante"][i])))
                    if goal_on:
                        goal_hist.append((int(arrays["final_goal"][i]), goal_reached(arrays, i),
                                          int(arrays["final_ante"][i])))
            done_np[:] = done
            st_rew[t].copy_(rew_host)
            st_done[t].copy_(done_host)
            if sl is not None:
                # after the step's rewards / flags are stored: restores rewrite the lanes' output rows
                sl.post_step(arrays, done, fin)
            t_env += time.perf_counter() - te
            global_step += N
        # bootstrap value of the state after the last step
        actor.load()
        _, fp = actor.act(int(token_counts_np(obs_host).max()), needy_count_np(obs_host))
        next_val = fp[:, FP_VALUE].clone()
        torch.cuda.synchronize() if device.type == "cuda" else None
        t_roll = time.perf_counter() - t_roll0

        # ---------------- GAE ----------------
        vals = st_fp[:, :, FP_VALUE]
        adv, ret = GU.gae(st_rew, st_done, vals, next_val, args.gamma, args.gae_lambda)

        # ---------------- update ----------------
        t_up0 = time.perf_counter()
        # same-luck replay: the demonstration rows (None when there are none) stay out of the advantage
        # normalisation and of the explained variance
        dmask = None if sl is None else sl.demo_mask(device)
        udata, b_ret, b_val = update_data(st, st_ip, st_fp, adv, ret, dmask)
        ntok_cpu = udata.ntok_cpu
        if dmask is not None:
            b_ret, b_val = b_ret[~dmask], b_val[~dmask]
        var_ret = float(b_ret.var())
        ev = 1.0 - float((b_ret - b_val).var()) / var_ret if var_ret > 1e-12 else 0.0
        if sl is not None:
            # demonstration rows: old log-prob of the forced action, value target = old value,
            # advantage = --sl-demo-adv, or -(--sl-contrast) on contrast rows (after the normalisation above)
            sl.patch_update(policy, udata, amp_dtype, device, micro)

        pi_l, v_l, ent_l, kl_l, cf_l = [], [], [], [], []
        stop = False
        for _ep in range(args.n_epochs):
            perm = np.random.permutation(total)
            for b0 in range(0, total, args.batch):
                eff = perm[b0:b0 + args.batch]
                eff = eff[np.argsort(ntok_cpu[eff], kind="stable")]  # K-homogeneous micro-batches
                while True:
                    try:
                        # all micro-batches of the effective batch: the summed gradient
                        # is left in p.grad, statistics stay on the device until here
                        acc_t = updater.accumulate(udata, eff, micro)
                        break
                    except torch.OutOfMemoryError:
                        # shared GPU: back off instead of dying; redo this effective batch
                        torch.cuda.empty_cache()
                        if micro <= 256:
                            raise
                        micro //= 2
                        clean_updates = 0
                        log(f"[oom] micro-batch -> {micro}")
                if anneal is not None:
                    anneal.freeze_grad()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                optim.step()
                if ema is not None:
                    ema_n += 1
                    d_ = min(args.ema_decay, (1.0 + ema_n) / (10.0 + ema_n))
                    with torch.no_grad():
                        for e, p_ in zip(ema, ema_params):
                            e.mul_(d_).add_(p_, alpha=1.0 - d_)
                if anneal is not None:
                    anneal.after_optim_step(global_step)
                acc = dict(zip(GU.STAT_NAMES, acc_t.tolist()))
                pi_l.append(acc["pi"]); v_l.append(acc["v"]); ent_l.append(acc["ent"])
                kl_l.append(acc["kl"]); cf_l.append(acc["cf"])
                if args.target_kl > 0 and acc["kl"] > args.target_kl:
                    stop = True
                    break
            if stop:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_up = time.perf_counter() - t_up0
        if updater.active and (update == 1 or update % 50 == 0):
            us = updater.stats
            log(f"[graph-update] rows {us['rows']:,}: {us['graph_chunks']} graph / {us['eager_chunks']} "
                f"eager chunks, padding {us['pad_rows'] / max(us['rows'], 1):.1%} of rows")
        if stake_hist and update % 25 == 0:
            log("[stakes] " + " | ".join(
                f"s{k} win {np.mean([w for w, _ in v]):.3f} ante {np.mean([a for _, a in v]):.2f} (n {len(v)})"
                for k, v in sorted(stake_hist.items())))
        if goal_hist and update % 25 == 0:
            log(goal_line(goal_hist))
        if build_on and update % 25 == 0:
            for line in build_lines(stats, np.sum(none_types, axis=0) if none_types else None):
                log(line)
        if types_on and none_types and update % 25 == 0:
            recent = list(none_types)[-TYPE_WINDOW:]
            log(type_line(np.sum(recent, axis=0), len(recent)))
        if wall_on and update % 25 == 0:
            for line in restart_lines(stats, vec.wall_stats(),
                                      (wall_rows[0], wall_rows[1], (wall_rows[2], wall_rows[3]))):
                log(line)
            wall_rows[:] = [0, 0, 0, 0]
        if sl is not None and update % 25 == 0:
            for line in sl.log_lines():
                log(line)
            sl.reset_window()
        if kit_on and update % 25 == 0 and (kit_hist["kit"] or kit_hist["plain"]):
            nk, npl = len(kit_hist["kit"]), len(kit_hist["plain"])

            def _kit_line(name, v):
                return (f"{name} win {np.mean([w for w, _ in v]):.3f} ante {np.mean([a for _, a in v]):.2f} (n {len(v)})"
                        if v else f"{name} -")
            log(f"[kits] share {nk / max(nk + npl, 1):.3f} | " + _kit_line("kit", kit_hist["kit"])
                + " | " + _kit_line("plain", kit_hist["plain"]))
        clean_updates += 1
        if micro < min(args.micro_batch, args.batch) and clean_updates >= 50:
            micro *= 2
            clean_updates = 0
            log(f"[oom] micro-batch restored -> {micro}")

        m = stats.means()
        t_tot = time.perf_counter() - t_roll0
        sps = total / t_tot
        log(f"upd {update:5d} | step {global_step:>13,} | sps {sps:7,.0f} (roll {total / t_roll:7,.0f}: "
            f"act {t_act:.2f}s env {t_env:.2f}s | upd {t_up:.2f}s) | ante {m['ante']:.2f} win {m['win']:.3f} "
            f"len {m['len']:.0f} | pi {np.mean(pi_l):+.4f} v {np.mean(v_l):.4f} ent {np.mean(ent_l):.3f} "
            f"kl {np.mean(kl_l):.4f} clip {np.mean(cf_l):.3f} ev {ev:.3f} | pool {len(pool.pool)} "
            f"fb {n_fallback} lr {lr_now:.2e}"
            + (f" | pv {float(anneal.w.detach()[anneal.idx]):.3f}" if anneal is not None else "")
            + (f" | paused {paused:.0f}s" if paused else ""))
        with open(prog_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [update, global_step, f"{(time.time() - t_start) / 60:.2f}", f"{sps:.0f}",
                 f"{total / t_roll:.0f}", f"{t_act:.3f}", f"{t_env:.3f}", f"{t_up:.3f}",
                 f"{np.mean(pi_l):.5f}", f"{np.mean(v_l):.5f}", f"{np.mean(ent_l):.4f}",
                 f"{np.mean(kl_l):.5f}", f"{np.mean(cf_l):.4f}", f"{ev:.4f}",
                 f"{m['ante']:.4f}", f"{m['win']:.4f}", f"{m['blinds']:.3f}", f"{m['len']:.1f}",
                 f"{m['ret']:.3f}", f"{m['trunc']:.4f}", stats.n_episodes, len(pool.pool),
                 n_fallback, f"{lr_now:.6f}", micro, f"{ram_free_gb():.1f}",
                 f"{commit_free_gb():.1f}", f"{process_commit_gb():.1f}"])
        if not all(math.isfinite(x) for x in (np.mean(pi_l), np.mean(v_l))):
            log("non-finite loss: stopping")
            save("nan_latest.pt")
            return 2

        if global_step - last_eval >= args.eval_every:
            last_eval = global_step
            do_eval()
        if global_step - last_snap >= args.snap_every:
            last_snap = global_step
            save(f"model_{global_step // 1_000_000}M.pt", with_optim=False, averaged=True)
        if time.time() - last_ckpt_t >= args.ckpt_minutes * 60.0:
            last_ckpt_t = time.time()
            save("latest.pt")     # resume point for the supervisor (crash / yield)

    if last_eval != global_step:      # not already evaluated at this very step
        do_eval()
    save("final.pt")
    save("final_model.pt", with_optim=False, averaged=True)
    log(f"done: {global_step:,} steps in {(time.time() - t_start) / 3600:.2f} h")
    return 0


def _main_logged() -> int:
    """Run main(); on any exception append the traceback to <run-dir>/crash.log
    (the interpreter can die noisily during CUDA teardown and bury it)."""
    try:
        return main()
    except BaseException as e:  # noqa: BLE001 - re-raised below
        if isinstance(e, SystemExit):
            raise
        import traceback
        try:
            rd = None
            for i, a in enumerate(sys.argv):
                if a == "--run-dir" and i + 1 < len(sys.argv):
                    rd = Path(sys.argv[i + 1])
                elif a.startswith("--run-dir="):
                    rd = Path(a.split("=", 1)[1])
            if rd is not None:
                rd.mkdir(parents=True, exist_ok=True)
                with open(rd / "crash.log", "a", encoding="utf-8") as f:
                    f.write(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n")
                    f.write(traceback.format_exc() + "\n")
        finally:
            raise


if __name__ == "__main__":
    raise SystemExit(_main_logged())
