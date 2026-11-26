"""Same-luck replay for train_v3 (`--same-luck`, docs/SAME_LUCK.md).

A share of the trainer's auto-resets become STUDY PLAYS: a fresh game's start state is snapshotted
and the same world (exact restore: same deck order, same future draws) is played K times in total by
the sampling policy. When the K plays have finished, the best one (highest undiscounted return G,
ties to the earliest) is REPLAYED once with its recorded actions forced (a DEMONSTRATION) if it beat
the mean of the others by at least the margin. In the PPO update a demonstration row gets a constant
advantage (`--sl-demo-adv`) after the batch's advantage normalisation, its old log-probability is
that of the forced action and its value target is its old value (no value-learning signal).

Plays 2..K and demonstrations are kept out of every statistic (`excl`); a study seed's first play is
an ordinary game and is counted. Nothing here is checkpointed.

v2 (docs/SAME_LUCK.md section 8), both off by default:
* `min_stake` (`--sl-min-stake`): a fresh game becomes a new study seed only if its stake (read from the
  env's lane state, `vec.lane_progress()["stake"]`) is at least this; otherwise it is an ordinary game.
* `contrast_adv` (`--sl-contrast`): when a seed's best play is queued as a demonstration, one of its
  LOWEST-G plays (strictly below the best; uniform among ties, kept by a reservoir choice as the plays
  finish) is queued with it as a CONTRAST replay, whose forced rows get the advantage -contrast_adv.

Hot path per env step (vectorised numpy over the recording / demonstration lanes): `pre_step`
fingerprints the states, forces the demonstration actions and records the study plays' actions;
`post_step` sums the rewards. Python loops run only over the lanes that finished a game.

Fingerprint: a 64-bit weighted sum (fixed random odd weights, wrap-around) over the lane's packed
mask rows (`mask_b` bit-packed, `mask_i`), its id row `obs_i` and the `global` float vector (bit
patterns); with `debug` the whole packed row (all of `obs_f` too). Equal masks mean the recorded
action is legal again; a demonstration whose state fingerprint differs from the recorded one is
aborted BEFORE the step (an illegal action cannot be undone after `step_arrays`).
"""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import balatro_env as be
import packed as P
from policy import IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT

COLS7 = np.array([IP_TYPE, IP_SUB, IP_PTR, IP_NTGT, IP_TGT, IP_TGT + 1, IP_TGT + 2], dtype=np.int64)
TYPE_NAMES = list(be.env_spec().get("ACTION_TYPES") or [])


def _goal_reached(arrays, i) -> bool:
    """As train_v3.goal_reached (kept here to avoid importing the trainer)."""
    return bool(arrays["final_goal_reached" if "final_goal_reached" in arrays else "final_won"][i] > 0)


class Fingerprint:
    """64-bit fingerprint of packed rows (module docs). Deterministic across processes."""

    def __init__(self, full: bool = False):
        self.full = bool(full)
        g = P.PACKED["obs_f"]["global"]
        self.g0, self.g1 = g["offset"], g["offset"] + g["len"]
        self._w: dict[int, np.ndarray] = {}

    def _weights(self, n: int) -> np.ndarray:
        w = self._w.get(n)
        if w is None:
            w = np.random.default_rng(0x5A3E_F1A9).integers(0, 2 ** 63, size=n, dtype=np.uint64)
            w = w * np.uint64(2) + np.uint64(1)          # odd: a single-word change always changes the sum
            self._w[n] = w
        return w

    def __call__(self, arrays, lanes: np.ndarray) -> np.ndarray:
        lanes = np.asarray(lanes, dtype=np.int64)
        n = len(lanes)
        if n == 0:
            return np.zeros(0, dtype=np.uint64)
        mb = np.packbits(arrays["mask_b"][lanes], axis=1)
        pad = (-mb.shape[1]) % 8
        if pad:
            mb = np.concatenate([mb, np.zeros((n, pad), dtype=np.uint8)], axis=1)
        parts = [np.ascontiguousarray(mb).view(np.uint64),
                 np.ascontiguousarray(arrays["mask_i"][lanes]).view(np.uint32).astype(np.uint64),
                 np.ascontiguousarray(arrays["obs_i"][lanes]).view(np.uint64)]
        if self.full:
            parts.append(np.ascontiguousarray(arrays["obs_f"][lanes]).view(np.uint32).astype(np.uint64))
        else:
            parts.append(np.ascontiguousarray(arrays["obs_f"][lanes, self.g0:self.g1]).view(np.uint32)
                         .astype(np.uint64))
        words = np.concatenate(parts, axis=1)
        with np.errstate(over="ignore"):
            return (words * self._weights(words.shape[1])).sum(axis=1, dtype=np.uint64)


class _Seed:
    __slots__ = ("sid", "handle", "start_fp", "stake", "assigned", "results", "best", "worst")

    def __init__(self, sid, handle, start_fp):
        self.sid, self.handle, self.start_fp = sid, handle, start_fp
        self.stake = None
        self.assigned = 1                 # the fresh game is play 0
        self.results: list[tuple] = []    # (play, G, won, ante, long)
        self.best = None                  # (G, play, act [n,7] int16 | None, fp [n] uint64 | None)
        # contrast only: the reservoir's current pick among the lowest-G plays so far
        self.worst = None                 # (G, ties seen, play, act | None, fp | None)


def common_prefix(a: np.ndarray, b: np.ndarray) -> int:
    """Number of leading steps where two recorded action sequences ([n, 7] int16) are equal."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    d = np.flatnonzero((a[:n] != b[:n]).any(axis=1))
    return int(d[0]) if d.size else n


def shared_rows(act_a, fp_a, act_b, fp_b) -> tuple[int, int]:
    """Rows of line a whose (state fingerprint, action) pair occurs ANYWHERE in line b, and rows of line a whose
    state occurs anywhere in line b (debug CSV: the rows where a +a and a -A term can fall on the same state and
    action, wherever the two lines meet, not only in their common prefix)."""
    sb = {int(f) for f in fp_b}
    sab = {(int(f), x.tobytes()) for f, x in zip(fp_b, act_b)}
    both = sum((int(f), x.tobytes()) in sab for f, x in zip(fp_a, act_a))
    return both, sum(int(f) in sb for f in fp_a)


class SameLuck:
    """Study seeds, recording, demonstrations and the update override (module docs).

    The trainer calls, per rollout: `begin_rollout()`; per step: `pre_step(t, ipn, arrays)` after the
    actor's actions reached the host and before `step_arrays` (returns True when it forced a lane:
    the trainer then copies the host actions to its rollout storage again), and
    `post_step(arrays, done, fin)` after the step's bookkeeping (it may restore lanes, which rewrites
    their rows of the shared output buffers); per update: `patch_update(...)` after the update data
    is built. `excl[i]` says whether the episode lane i is playing must stay out of the statistics.
    """

    def __init__(self, vec, n: int, t_len: int, *, share: float, plays: int, margin: float,
                 demo_share: float, demo_adv: float, max_steps: int, seed: int, log=print,
                 debug: bool = False, debug_dir=None, min_stake: int = 0, contrast_adv: float = 0.0):
        if plays < 2:
            raise ValueError("--sl-plays must be at least 2")
        if not 0.0 <= share <= 1.0 or not 0.0 <= demo_share <= 1.0:
            raise ValueError("--sl-share and --sl-demo-share must be in [0, 1]")
        if not 0 <= int(min_stake) <= 8:
            raise ValueError("--sl-min-stake must be in 0..8")
        if not float(contrast_adv) >= 0.0:
            raise ValueError("--sl-contrast must be >= 0 (the contrast rows get minus this advantage)")
        self.vec, self.N, self.T = vec, int(n), int(t_len)
        self.share, self.K, self.margin = float(share), int(plays), float(margin)
        self.demo_adv, self.max_steps = float(demo_adv), int(max_steps)
        self.min_stake = int(min_stake)
        self.contrast_adv = float(contrast_adv)
        self.contrast = self.contrast_adv > 0.0
        self.D = int(np.floor(demo_share * n + 1e-9))
        self.rng = np.random.default_rng(int(seed) ^ 0x5A3E)
        # the contrast reservoir's own stream (the share draws above stay as without the option)
        self.rng_c = np.random.default_rng(int(seed) ^ 0xC0A7)
        self._lp_stake = None                       # lane stakes, read once per post_step (min_stake)
        self.log = log
        self.debug = bool(debug)
        self.fp = Fingerprint(full=debug)
        N, S = self.N, self.max_steps
        # per lane
        self.rec = np.zeros(N, dtype=bool)          # a study play, recorded
        self.excl = np.zeros(N, dtype=bool)         # the running episode stays out of the statistics
        self.demo = np.zeros(N, dtype=bool)         # forcing a demonstration
        self.seed_of = np.full(N, -1, dtype=np.int64)
        self.play_of = np.zeros(N, dtype=np.int64)
        self.pos = np.zeros(N, dtype=np.int64)
        self.ret = np.zeros(N, dtype=np.float64)
        self.long_ = np.zeros(N, dtype=bool)
        self.rec_act = np.zeros((N, S, 7), dtype=np.int16)
        self.rec_fp = np.zeros((N, S), dtype=np.uint64)
        # demonstration slots
        D = max(self.D, 0)
        self.dem_slot = np.full(N, -1, dtype=np.int64)
        self.dem_act = np.zeros((D, S, 7), dtype=np.int16)
        self.dem_fp = np.zeros((D, S), dtype=np.uint64)
        self.dem_len = np.zeros(D, dtype=np.int64)
        self.dem_G = np.zeros(D, dtype=np.float64)
        self.dem_sid = np.zeros(D, dtype=np.int64)
        self.dem_neg = np.zeros(D, dtype=bool)      # the slot replays a contrast line
        self.free_slots = list(range(D))[::-1]
        # per rollout
        self.demo_rows = np.zeros((self.T, N), dtype=bool)   # every forced row (both kinds)
        self.neg_rows = np.zeros((self.T, N), dtype=bool)    # of which contrast rows
        # seeds and queues
        self.seeds: dict[int, _Seed] = {}
        self.fill: deque = deque()                  # seed ids still needing plays
        # scheduled replays: (handle, act, fp, G, sid, start_fp, contrast); a seed's best and contrast
        # replays are queued together and share the snapshot, freed after the last restore (h_refs)
        self.queue: deque = deque()
        self.h_refs: dict = {}
        # snapshots whose last queued replay left the queue (started or dropped): freed at the end of post_step,
        # AFTER that step's restores (a drop by the queue cap can release a snapshot whose other replay was
        # started earlier in the same post_step and is still waiting for its restore)
        self._free_after: list = []
        self.next_sid = 0
        self.curr: set = set()                      # the hard-seed pool's seeds (never a study seed)
        # cumulative counters (demos_*: every replay, both kinds; contrasts_*: of which contrast replays)
        self.c = dict(seeds=0, closed=0, demos_queued=0, demos_started=0, demos_done=0, demo_steps=0,
                      aborts=0, end_mismatch=0, ret_mismatch=0, restore_mismatch=0, restores=0,
                      long_plays=0, long_best=0, dropped=0, study_plays=0, pool_skips=0,
                      stake_refusals=0, contrasts_queued=0, contrasts_started=0, contrasts_done=0,
                      contrasts_aborted=0, contrast_steps=0, long_contrast=0)
        # window (since the last log line)
        self.win: list[dict] = []
        self.w_rows = 0
        self.w_demo_rows = 0
        nt = len(TYPE_NAMES) + 1                    # + the fallback row (-1)
        self.w_types_all = np.zeros(nt, dtype=np.int64)
        self.w_types_demo = np.zeros(nt, dtype=np.int64)
        self.w_host_s = 0.0
        self.w_steps = 0
        self.w_patch_s = 0.0
        self.w_updates = 0
        # demonstration rows seen by patch_update: summed log pi(forced), log pi(sampled) of the same
        # states, rows with pi(forced) > 0.9, rows
        self.w_lp_forced = self.w_lp_sampled = self.w_lp_sure = 0.0
        self.w_lp_rows = 0
        # contrast: rows, the same three sums over the contrast rows, common prefixes of closed seeds
        self.w_neg_rows = 0
        self.w_lpc_forced = self.w_lpc_sampled = self.w_lpc_sure = 0.0
        self.w_lpc_rows = 0
        self.w_prefix: list[tuple[int, float]] = []
        if self.D == 0:
            log(f"[same-luck] note: --sl-demo-share {demo_share} x {N} lanes gives no demonstration lane; "
                f"study seeds are played and logged but never demonstrated")
        self.debug_dir = Path(debug_dir) if (debug and debug_dir) else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            with open(self.debug_dir / "same_luck_plays.csv", "w", newline="") as f:
                csv.writer(f).writerow(["sid", "play", "stake", "G", "won", "ante", "steps", "long"])
            with open(self.debug_dir / "same_luck_seeds.csv", "w", newline="") as f:
                csv.writer(f).writerow(["sid", "stake", "best_play", "G_best", "margin", "demo", "worst_play",
                                        "G_worst", "worst_ties", "contrast", "prefix", "len_best", "len_worst",
                                        "fp_prefix", "shared_rows", "shared_states"])
            # fp_prefix: leading steps with equal state fingerprints; shared_rows / shared_states: rows of the best
            # line whose (state, action) / state occurs anywhere in the losing line (`shared_rows`)
            with open(self.debug_dir / "same_luck_demos.csv", "w", newline="") as f:
                # G_rec: the recorded G of the replayed line (the best play's, or the contrast play's)
                csv.writer(f).writerow(["sid", "lane", "len", "forced", "outcome", "G", "G_rec", "kind"])

    # ------------------------------------------------------------------ setup
    def set_curriculum(self, seeds) -> None:
        """The seed list last given to `vec.set_curriculum`: a reset to one of them is never a study seed."""
        self.curr = set(seeds)

    def begin_rollout(self) -> None:
        self.demo_rows[:] = False
        if self.contrast:
            self.neg_rows[:] = False

    # ------------------------------------------------------------------ per step
    def pre_step(self, t: int, ipn: np.ndarray, arrays) -> bool:
        """Before `step_arrays`: abort diverged demonstrations, force the others' recorded actions into
        `ipn` (the host action pack, edited in place), record the study plays' actions."""
        t0 = time.perf_counter()
        self.w_types_all += np.bincount(ipn[:, IP_TYPE] + 1, minlength=len(self.w_types_all))
        self.w_rows += self.N
        R = np.flatnonzero(self.rec & ~self.long_)
        if R.size:
            full = self.pos[R] >= self.max_steps
            if full.any():                               # longer than --sl-max-steps: not eligible
                self.long_[R[full]] = True
                self.c["long_plays"] += int(full.sum())
                R = R[~full]
        Dl = np.flatnonzero(self.demo)
        forced = False
        lanes = np.concatenate([R, Dl]) if Dl.size else R
        if lanes.size == 0:
            self.w_host_s += time.perf_counter() - t0
            return False
        fps = self.fp(arrays, lanes)
        if Dl.size:
            fd = fps[R.size:]
            s, p = self.dem_slot[Dl], self.pos[Dl]
            ok = fd == self.dem_fp[s, p]
            if not ok.all():
                for i in Dl[~ok]:
                    self._abort(int(i), "abort")
            g = Dl[ok]
            if g.size:
                sg, pg = s[ok], p[ok]
                ipn[g[:, None], COLS7[None, :]] = self.dem_act[sg, pg].astype(np.int64)
                self.demo_rows[t, g] = True
                if self.contrast:
                    ng = self.dem_neg[sg]
                    self.neg_rows[t, g] = ng
                    k = int(ng.sum())
                    self.c["contrast_steps"] += k
                    self.w_neg_rows += k
                self.pos[g] += 1
                self.c["demo_steps"] += int(g.size)
                self.w_demo_rows += int(g.size)
                self.w_types_demo += np.bincount(ipn[g, IP_TYPE] + 1, minlength=len(self.w_types_demo))
                forced = True
        if R.size:
            a = ipn[R[:, None], COLS7[None, :]]
            if a.size and (a.max() > 32767 or a.min() < -32768):
                raise OverflowError("an action field does not fit the int16 recording buffer")
            p = self.pos[R]
            self.rec_act[R, p] = a.astype(np.int16)
            self.rec_fp[R, p] = fps[:R.size]
            self.pos[R] += 1
        self.w_host_s += time.perf_counter() - t0
        return forced

    def post_step(self, arrays, done: np.ndarray, fin) -> None:
        """After the step's bookkeeping (EpisodeStats, take_finished, rollout storage): sum the rewards,
        check the demonstrations' ends, close the finished plays and start the lanes' next games
        (restores for the whole step in one call)."""
        t0 = time.perf_counter()
        self.ret += arrays["reward"]
        self.w_steps += 1
        done = np.asarray(done, dtype=bool)
        Dl = np.flatnonzero(self.demo)
        if Dl.size:
            s = self.dem_slot[Dl]
            at_end = self.pos[Dl] >= self.dem_len[s]
            late = at_end & ~done[Dl]
            for i in Dl[late]:                            # actions used up, game not over
                self._abort(int(i), "end_late")
        if not fin:
            self.w_host_s += time.perf_counter() - t0
            return
        restores: list[tuple[int, int, np.uint64]] = []   # (lane, handle, expected start fingerprint)
        to_free = self._free_after                        # freed after the restores below
        self._lp_stake = None                             # restores are applied after the loop below
        for i, _played, reset_to in fin:
            i = int(i)
            self._finish(i, arrays)
            self._next_game(i, reset_to, arrays, restores, to_free)
        if restores:
            lanes = [r[0] for r in restores]
            self.vec.restore(lanes, [r[1] for r in restores])
            self.c["restores"] += len(lanes)
            got = self.fp(arrays, np.array(lanes))
            exp = np.array([r[2] for r in restores], dtype=np.uint64)
            self.c["restore_mismatch"] += int((got != exp).sum())
        if to_free:
            self.vec.free_snapshots(list(to_free))
            to_free.clear()
        self.w_host_s += time.perf_counter() - t0

    # ------------------------------------------------------------------ episode ends
    def _abort(self, i: int, why: str) -> None:
        """Stop forcing lane i; its game goes on as ordinary rows (still out of the statistics)."""
        self.c["aborts" if why == "abort" else "end_mismatch"] += 1
        if self.dem_neg[self.dem_slot[i]]:
            self.c["contrasts_aborted"] += 1
        self._demo_log(i, why, None)
        self._release_slot(i)

    def _release_slot(self, i: int) -> None:
        if self.dem_slot[i] >= 0:
            self.free_slots.append(int(self.dem_slot[i]))
        self.dem_slot[i] = -1
        self.demo[i] = False

    def _demo_log(self, i: int, outcome: str, G) -> None:
        if self.debug_dir is None:
            return
        s = int(self.dem_slot[i])
        with open(self.debug_dir / "same_luck_demos.csv", "a", newline="") as f:
            csv.writer(f).writerow([int(self.dem_sid[s]), i, int(self.dem_len[s]), int(self.pos[i]), outcome,
                                    "" if G is None else repr(float(G)), repr(float(self.dem_G[s])),
                                    "contrast" if self.dem_neg[s] else "best"])

    def _offer_worst(self, sd: _Seed, play: int, G: float, line) -> None:
        """Contrast reservoir: keep ONE play drawn uniformly among the plays with the lowest G so far.
        `line()` returns (act, fp) copies of the play's recorded line, or (None, None) for a long play;
        it is called only when the play is kept (constant extra memory per open seed)."""
        w = sd.worst
        if w is None or G < w[0]:
            act, fp = line()
            sd.worst = (G, 1, play, act, fp)
        elif G == w[0]:
            ties = w[1] + 1
            if int(self.rng_c.integers(ties)) == 0:     # the new play replaces the pick with prob 1 / ties
                act, fp = line()
                sd.worst = (G, ties, play, act, fp)
            else:
                sd.worst = (w[0], ties, w[2], w[3], w[4])

    def _finish(self, i: int, arrays) -> None:
        """Lane i's game just ended (arrays hold its final_* and the step's reward)."""
        if self.demo[i]:
            s = int(self.dem_slot[i])
            neg = bool(self.dem_neg[s])
            if self.pos[i] < self.dem_len[s]:
                self.c["end_mismatch"] += 1               # the game ended before the actions ran out
                self.c["contrasts_aborted"] += int(neg)
                self._demo_log(i, "end_early", self.ret[i])
            else:
                self.c["demos_done"] += 1
                self.c["contrasts_done"] += int(neg)
                if self.ret[i] != self.dem_G[s]:
                    self.c["ret_mismatch"] += 1
                self._demo_log(i, "ok" if self.ret[i] == self.dem_G[s] else "ret_mismatch", self.ret[i])
            self._release_slot(i)
        elif self.rec[i]:
            sd = self.seeds[int(self.seed_of[i])]
            play, G, long_ = int(self.play_of[i]), float(self.ret[i]), bool(self.long_[i])
            won, ante = _goal_reached(arrays, i), int(arrays["final_ante"][i])
            if sd.stake is None:
                sd.stake = int(arrays["final_stake"][i])
            sd.results.append((play, G, won, ante, long_))
            copied = []

            def line():
                # one copy of this play's recorded line, shared by the best and the contrast pick
                if not copied:
                    n = int(self.pos[i])
                    copied.append((None, None) if long_ else (self.rec_act[i, :n].copy(), self.rec_fp[i, :n].copy()))
                return copied[0]
            b = sd.best
            if b is None or G > b[0] or (G == b[0] and play < b[1]):
                act, fp = line()
                sd.best = (G, play, act, fp)
            if self.contrast:
                self._offer_worst(sd, play, G, line)
            if self.debug_dir is not None:
                with open(self.debug_dir / "same_luck_plays.csv", "a", newline="") as f:
                    csv.writer(f).writerow([sd.sid, play, sd.stake, repr(G), int(won), ante, int(self.pos[i]),
                                            int(long_)])
            if len(sd.results) == self.K:
                self._close(sd)
        self.rec[i] = self.excl[i] = self.demo[i] = self.long_[i] = False
        self.seed_of[i] = -1
        self.play_of[i] = 0
        self.pos[i] = 0
        self.ret[i] = 0.0

    def _close(self, sd: _Seed) -> None:
        res = sorted(sd.results)                          # by play index
        G = np.array([r[1] for r in res])
        b = int(np.argmax(G))                             # ties: the earliest play
        m = float(G[b] - np.delete(G, b).mean())
        assert sd.best is not None and sd.best[1] == res[b][0], (sd.best, res)
        long_best = sd.best[2] is None
        demo = m >= self.margin and not long_best and self.D > 0
        self.c["closed"] += 1
        self.c["long_best"] += int(long_best and m >= self.margin)
        # contrast: the reservoir's pick among the lowest-G plays, only when strictly below the best
        w = sd.worst if self.contrast else None
        below = w is not None and w[0] < G[b]
        if w is not None:
            assert w[0] == G.min() and res[w[2]][1] == w[0] and w[1] == int((G == w[0]).sum()), (w[:3], G)
        contrast = demo and below and w[3] is not None
        prefix = None
        if below and w[3] is not None and not long_best:
            # where the best and the losing line act alike (the part where their two terms cancel)
            prefix = common_prefix(sd.best[2], w[3])
            self.w_prefix.append((prefix, prefix / max(min(len(sd.best[2]), len(w[3])), 1)))
        if demo:
            self.queue.append((sd.handle, sd.best[2], sd.best[3], float(G[b]), sd.sid, sd.start_fp, False))
            self.c["demos_queued"] += 1
            self.h_refs[sd.handle] = 1
            if contrast:
                self.queue.append((sd.handle, w[3], w[4], float(w[0]), sd.sid, sd.start_fp, True))
                self.c["contrasts_queued"] += 1
                self.h_refs[sd.handle] = 2
            elif below and w[3] is None:
                self.c["long_contrast"] += 1              # the losing line is too long: best line only
            while len(self.queue) > 4 * self.N:
                # a dropped replay's snapshot may still have a restore pending in this post_step (its partner
                # was started by an earlier lane of the same step): free it only after the step's restores
                old = self.queue.popleft()
                self._unref(old[0], self._free_after)
                self.c["dropped"] += 1
                if self.queue and self.queue[0][4] == old[4]:   # its partner (the same seed's other replay)
                    self._unref(self.queue.popleft()[0], self._free_after)
                    self.c["dropped"] += 1
        else:
            self.vec.free_snapshots([sd.handle])
        self.win.append(dict(stake=sd.stake, wins=[r[2] for r in res], antes=[r[3] for r in res],
                             G=G, m=m, demo=demo, contrast=contrast))
        if self.debug_dir is not None:
            sh = ("", "") if prefix is None else shared_rows(sd.best[2], sd.best[3], w[3], w[4])
            with open(self.debug_dir / "same_luck_seeds.csv", "a", newline="") as f:
                csv.writer(f).writerow([sd.sid, sd.stake, res[b][0], repr(float(G[b])), repr(m), int(demo),
                                        "" if w is None else w[2], "" if w is None else repr(float(w[0])),
                                        "" if w is None else w[1], int(contrast), "" if prefix is None else prefix,
                                        "" if long_best else len(sd.best[2]),
                                        "" if w is None or w[3] is None else len(w[3]),
                                        "" if prefix is None else common_prefix(sd.best[3][:, None], w[4][:, None]),
                                        *sh])
        del self.seeds[sd.sid]

    def _unref(self, h, to_free: list) -> None:
        """One queued replay of snapshot h left the queue (started or dropped); `to_free` is the list post_step
        frees after its restores. The snapshot is freed after its seed's last replay."""
        self.h_refs[h] -= 1
        if self.h_refs[h] == 0:
            del self.h_refs[h]
            to_free.append(h)

    def _next_game(self, i: int, reset_to: str, arrays, restores: list, to_free: list) -> None:
        """Choose lane i's next game: a demonstration, a study play, or its auto-reset game."""
        if self.queue and self.free_slots:
            h, act, fp, G, sid, start_fp, neg = self.queue.popleft()
            s = self.free_slots.pop()
            n = len(fp)
            self.dem_act[s, :n] = act
            self.dem_fp[s, :n] = fp
            self.dem_len[s], self.dem_G[s], self.dem_sid[s] = n, G, sid
            self.dem_neg[s] = neg
            self.dem_slot[i] = s
            self.demo[i] = self.excl[i] = True
            self.pos[i] = 0
            restores.append((i, h, start_fp))
            self._unref(h, to_free)                       # freed after the seed's last replay restore
            self.c["demos_started"] += 1
            self.c["contrasts_started"] += int(neg)
            return
        if self.share <= 0.0 or self.rng.random() >= self.share:
            return                                        # an ordinary game
        if self.fill:
            sd = self.seeds[self.fill[0]]
            self.play_of[i] = sd.assigned
            sd.assigned += 1
            if sd.assigned >= self.K:
                self.fill.popleft()
            self.seed_of[i] = sd.sid
            self.rec[i] = self.excl[i] = True
            restores.append((i, sd.handle, sd.start_fp))
            self.c["study_plays"] += 1
            return
        if reset_to in self.curr:
            self.c["pool_skips"] += 1                     # a hard-pool seed: played as an ordinary game
            return
        if self.min_stake > 0:
            if self._lp_stake is None:                    # the stake of the game each lane plays NOW
                self._lp_stake = self.vec.lane_progress()["stake"]
            if int(self._lp_stake[i]) < self.min_stake:
                self.c["stake_refusals"] += 1             # below --sl-min-stake: an ordinary game
                return
        h = self.vec.snapshot(i)
        sd = _Seed(self.next_sid, h, self.fp(arrays, np.array([i]))[0])
        self.next_sid += 1
        self.seeds[sd.sid] = sd
        self.fill.append(sd.sid)
        self.seed_of[i] = sd.sid
        self.play_of[i] = 0
        self.rec[i] = True
        self.excl[i] = False                               # the first play is an ordinary game
        self.c["seeds"] += 1
        self.c["study_plays"] += 1

    # ------------------------------------------------------------------ update
    def demo_row_count(self) -> int:
        return int(self.demo_rows.sum())

    def demo_mask(self, device):
        """This rollout's demonstration rows as a bool tensor [T * N] (row = t * N + n) on `device`, or None
        when there are none (the trainer then runs exactly the code of a run without the flag)."""
        if not self.demo_rows.any():
            return None
        return torch.from_numpy(self.demo_rows.reshape(-1).copy()).to(device)

    @torch.no_grad()
    def patch_update(self, policy, udata, amp_dtype, device, micro: int) -> int:
        """Override the update data of this rollout's demonstration rows (row = t * N + n): old log-prob =
        log pi(forced action | state) and value target = old value, both from one batched evaluate under
        the policy that collected the rollout, advantage = `demo_adv` (after the normalisation). Returns
        the number of rows patched."""
        import graph_update as GU
        t0 = time.perf_counter()
        idx = np.flatnonzero(self.demo_rows.reshape(-1))
        self.w_updates += 1
        if idx.size == 0:
            return 0
        idx = idx[np.argsort(udata.ntok_cpu[idx], kind="stable")]
        buckets = GU._buckets_of(policy)
        n_tok = getattr(policy, "n_tokens", None)
        lp_sum = torch.zeros(3, device=device)
        # contrast rows (all False without the option): advantage -contrast_adv, diagnostics apart
        negs = self.neg_rows.reshape(-1)[idx] if self.contrast else None
        if negs is not None:
            lpc_sum = torch.zeros(3, device=device)
            adv_rows = np.where(negs, -self.contrast_adv, self.demo_adv).astype(np.float32)
        for m0, m1, k in GU.plan_chunks(udata.ntok_cpu[idx], micro, buckets):
            rows = torch.as_tensor(idx[m0:m1], device=device)
            mo = P.obs_dict(udata.obs_f[rows], udata.obs_i[rows])
            mm = P.mask_dict(udata.mask_b[rows], udata.mask_i[rows])
            ip = udata.ip[rows]
            ma = {"a_type": ip[:, IP_TYPE], "a_sub": ip[:, IP_SUB], "a_ptr": ip[:, IP_PTR], "a_ntgt": ip[:, IP_NTGT],
                  "a_tgt": ip[:, IP_TGT:IP_TGT + MAX_TGT]}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None), \
                    policy.with_ext(None):
                e = policy.evaluate(mo, mm, ma, k_tokens=None if (n_tok is not None and k >= n_tok) else k)
            # diagnostics: log-prob of the forced action against that of the action the policy sampled
            # in the same state (still in AUX_LOGP); summed on the device, read once below
            lp_forced = e["logp"].float()
            if negs is None:
                lp_sum = lp_sum + torch.stack([lp_forced.sum(), udata.aux[rows, GU.AUX_LOGP].sum(),
                                               (lp_forced > -0.1).float().sum()])
                udata.aux[rows, GU.AUX_ADV] = self.demo_adv
            else:
                ng = torch.as_tensor(negs[m0:m1], device=device)
                lp_s = udata.aux[rows, GU.AUX_LOGP]
                sure = (lp_forced > -0.1).float()
                for acc, sel in ((0, ~ng), (1, ng)):
                    v = torch.stack([torch.where(sel, lp_forced, 0.0).sum(), torch.where(sel, lp_s, 0.0).sum(),
                                     torch.where(sel, sure, 0.0).sum()])
                    if acc == 0:
                        lp_sum = lp_sum + v
                    else:
                        lpc_sum = lpc_sum + v
                udata.aux[rows, GU.AUX_ADV] = torch.as_tensor(adv_rows[m0:m1], device=device).to(udata.aux.dtype)
            udata.aux[rows, GU.AUX_LOGP] = lp_forced
            udata.aux[rows, GU.AUX_RET] = e["value"].float()
        s = lp_sum.tolist() if negs is None else torch.cat([lp_sum, lpc_sum]).tolist()   # one device read
        n_neg = int(negs.sum()) if negs is not None else 0
        self.w_lp_forced += s[0]
        self.w_lp_sampled += s[1]
        self.w_lp_sure += s[2]
        self.w_lp_rows += int(idx.size) - n_neg
        if negs is not None:
            sc = s[3:]
            self.w_lpc_forced += sc[0]
            self.w_lpc_sampled += sc[1]
            self.w_lpc_sure += sc[2]
            self.w_lpc_rows += n_neg
        self.w_patch_s += time.perf_counter() - t0
        return int(idx.size)

    # ------------------------------------------------------------------ logging
    def log_lines(self) -> list[str]:
        w = self.win
        n = len(w)
        out = []
        if n:
            dm = [x for x in w if x["demo"]]
            sp = float(np.mean([x["G"].std() for x in w]))

            def grp(name, sel):
                if not sel:
                    return f"{name} -"
                one = np.mean([np.mean(x["wins"]) for x in sel])
                anyk = np.mean([float(any(x["wins"])) for x in sel])
                ante = np.mean([np.mean(x["antes"]) for x in sel])
                best = np.mean([max(x["antes"]) for x in sel])
                return (f"{name} one {one:.3f} any-of-{self.K} {anyk:.3f} ante {ante:.2f} best {best:.2f} "
                        f"(n {len(sel)})")
            cst = ""
            if self.contrast:
                cst = f" contrast {np.mean([x['contrast'] for x in w]):.3f}"
            out.append(
                f"[same-luck] seeds closed {n}: demo {len(dm) / n:.3f}"
                + (f" margin {np.mean([x['m'] for x in dm]):.3f}" if dm else "") + cst
                + f" | all seeds: margin {np.mean([x['m'] for x in w]):.3f} G spread {sp:.3f} | "
                + grp("s1-4", [x for x in w if x["stake"] <= 4]) + " | "
                + grp("s5-8", [x for x in w if x["stake"] >= 5]))
        else:
            out.append("[same-luck] seeds closed 0")
        if self.contrast:
            # common prefix of the best and the losing line, over the closed seeds where both were recorded
            if self.w_prefix:
                pl = np.array([p[0] for p in self.w_prefix], dtype=np.float64)
                ps = np.array([p[1] for p in self.w_prefix], dtype=np.float64)
                out[-1] += (f" | prefix best/losing: steps mean {pl.mean():.1f} median {np.median(pl):.1f}, share "
                            f"of the shorter mean {ps.mean():.3f} median {np.median(ps):.3f} (n {len(pl)})")
            else:
                out[-1] += " | prefix best/losing: -"
        share = self.w_demo_rows / max(self.w_rows, 1)
        mix = ""
        if self.w_types_demo.sum() > 0:
            td = self.w_types_demo / self.w_types_demo.sum()
            ta = self.w_types_all / max(self.w_types_all.sum(), 1)
            names = ["fallback"] + TYPE_NAMES
            top = np.argsort(-td, kind="stable")[:4]
            mix = " (type share demo/all: " + " ".join(f"{names[j]} {td[j]:.2f}/{ta[j]:.2f}" for j in top) + ")"
        if not self.contrast:
            if self.w_lp_rows:
                r = self.w_lp_rows
                # how surprising the forced actions are to the policy that collected them: mean log
                # pi(forced), mean log pi(sampled) in the same states, share of rows with pi(forced) > 0.9
                mix += (f" | logp forced {self.w_lp_forced / r:.3f} sampled {self.w_lp_sampled / r:.3f} "
                        f"sure {self.w_lp_sure / r:.3f}")
        else:
            def lp(name, f_, s_, u_, r):
                return (f"{name} forced {f_ / r:.3f} sampled {s_ / r:.3f} sure {u_ / r:.3f}" if r else f"{name} -")
            mix = (f" (+ {(self.w_demo_rows - self.w_neg_rows) / max(self.w_rows, 1):.4f} - "
                   f"{self.w_neg_rows / max(self.w_rows, 1):.4f})" + mix
                   + " | logp " + lp("+", self.w_lp_forced, self.w_lp_sampled, self.w_lp_sure, self.w_lp_rows)
                   + " " + lp("-", self.w_lpc_forced, self.w_lpc_sampled, self.w_lpc_sure, self.w_lpc_rows))
        c = self.c
        extra = ""
        if self.contrast:
            extra += (f" | contrasts started {c['contrasts_started']} done {c['contrasts_done']} aborted "
                      f"{c['contrasts_aborted']} steps {c['contrast_steps']:,} long {c['long_contrast']}")
        out.append(
            f"[same-luck] demo rows {share:.4f} of {self.w_rows:,}{mix} | demos started {c['demos_started']} "
            f"done {c['demos_done']} steps {c['demo_steps']:,}{extra} | aborts {c['aborts']} end mismatches "
            f"{c['end_mismatch']} ret mismatches {c['ret_mismatch']} restore mismatches {c['restore_mismatch']} | "
            f"snapshots {self.vec.num_snapshots} open seeds {len(self.seeds)} queue {len(self.queue)} demo lanes "
            f"{int(self.demo.sum())}/{self.D} | long plays {c['long_plays']} long best {c['long_best']} dropped "
            f"{c['dropped']} pool skips {c['pool_skips']}"
            + (f" stake refusals {c['stake_refusals']}" if self.min_stake > 0 else "")
            + f" | host {1e3 * self.w_host_s / max(self.w_steps, 1):.3f} "
            f"ms/step, demo evaluate {self.w_patch_s / max(self.w_updates, 1):.3f} s/update")
        return out

    def reset_window(self) -> None:
        self.win = []
        self.w_rows = self.w_demo_rows = 0
        self.w_types_all[:] = 0
        self.w_types_demo[:] = 0
        self.w_host_s = self.w_patch_s = 0.0
        self.w_steps = self.w_updates = 0
        self.w_lp_forced = self.w_lp_sampled = self.w_lp_sure = 0.0
        self.w_lp_rows = 0
        self.w_neg_rows = 0
        self.w_lpc_forced = self.w_lpc_sampled = self.w_lpc_sure = 0.0
        self.w_lpc_rows = 0
        self.w_prefix = []
