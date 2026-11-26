"""PPO update micro-steps replayed from CUDA graphs (train_v3 --graph-update).

Why: policy.evaluate() forward+backward is DISPATCH-bound at the micro-batch
sizes that fit in memory (~60-70 ms per micro-batch whether it holds 512, 1024
or 2048 rows; the development log 2.4). Acting had the same disease and CUDA
graphs fixed it. This module does the same for the update, with EXACTLY the
same optimisation step:

* `UpdateNet` is one micro-batch of the PPO loss (policy.evaluate + the
  clipped-surrogate / value / entropy terms) written with explicit per-row
  weights, so a micro-batch padded with zero-weight rows to a fixed size gives
  the same loss, the same statistics and the same gradient (zero rows are exact
  no-ops: every term is `sum(row_term * weight) / true_count`).
* `PPOUpdater.accumulate()` forms the K-homogeneous micro-batches exactly like
  the original loop (`plan_chunks`), gathers each into static buffers and runs
  it either eagerly, or from a CUDA graph (one per K bucket, fixed row count):

    mode "manual"   (default) one graph holds forward + loss + backward + the
                    in-place accumulation into the persistent `p.grad` buffers
                    + the statistics accumulator. All buckets share ONE memory
                    pool (activations are freed at the end of each capture, so
                    the pool is ~one bucket's worth).
    mode "callable" torch.cuda.make_graphed_callables over UpdateNet (forward
                    graph + backward graph; autograd accumulates the grads).
                    Activations are kept alive between a callable's forward and
                    backward, so buckets cannot reuse each other's memory.

* Row split: the subset head's extension rows (slots 8..9 of the hand window)
  are only computed for a gather of `pick_ext(0, rows)` rows holding more than 8
  hand cards (`BalatroPolicy.ext_rows`), so the update costs what the 8-slot head
  cost, not 2.9x. When an effective batch has more such rows than the gathers hold
  (Painted Deck / Paint Brush mixes: 25-35% of rows), its rows are first split
  into the rows with more than 8 cards and the others (each group still sorted
  by token count): the plain chunks keep the gathered graphs, the others replay
  dense-head graphs ("manual" mode: captured lazily, before the batch's first
  replay, the first time a (K, rows) shape needs one; "callable" mode and eager
  runs fall back to the eager dense head).

* The optimizer (fused Adam), clip_grad_norm_ and the LR schedule stay eager,
  outside the graphs; weights are updated in place so replays see them.

Also here: `legacy_accumulate` (the pre-graph loop, verbatim semantics; the
reference for tests and benchmarks), `gae`, and `collect_rollout`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

import packed as P
from policy import (
    BASE_WINDOW, C_PRESENT, F_CARD, IP_COLS, IP_NTGT, IP_NTOK, IP_PTR, IP_SUB, IP_TGT, IP_TYPE,
    IP_VALID, K_BUCKETS, MAX_HAND, MAX_TGT, N_TOKENS, pick_ext, pick_k,
)

PACKED_KEYS = ("obs_f", "obs_i", "mask_b", "mask_i")
# aux columns (float32): old log-prob, normalised advantage, return, loss weight
# (the policy's `valid` flag: 0 = env-chosen fallback row, no policy/entropy
# term). The value loss counts every real row.
AUX_LOGP, AUX_ADV, AUX_RET, AUX_W, N_AUX = 0, 1, 2, 3, 4
N_STATS = 5   # pi, v, ent, kl, clipfrac (each already scaled by frac)
STAT_NAMES = ("pi", "v", "ent", "kl", "cf")
DATA_KEYS = PACKED_KEYS + ("ip", "aux")


@dataclass(frozen=True)
class Hparams:
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5


# --------------------------------------------------------------------------
# the micro-batch loss
# --------------------------------------------------------------------------

class UpdateNet(nn.Module):
    """One PPO micro-batch: obs/masks/actions -> (scaled loss, statistics).

    Inputs (all tensors, fixed shapes -> graph-capturable): packed obs/mask
    buffers, `ip` (rows, IP_COLS) int64 action pack, `aux` (rows, N_AUX) f32,
    `r` (rows,) f32 real-row indicator (0 on padding rows) and `scal` (1,) f32
    = frac = n_real / n_effective_batch.

    loss  = frac * (pg_loss - ent_coef * ent + vf_coef * v_loss), where
      pg_loss = sum(pg * w * r) / max(1, sum(w * r))        (w = aux valid flag)
      ent     = sum(entropy * w * r) / max(1, sum(w * r))
      v_loss  = 0.5 * sum((value - ret)^2 * r) / max(1, sum(r))
    stats = frac * [pg_loss, v_loss, ent, kl, clipfrac]  (detached).
    With r == 1 everywhere these are exactly the original loop's expressions.
    """

    def __init__(self, policy: nn.Module, k: int, hp: Hparams, amp_dtype,
                 autocast_cache: bool = True, ext=None):
        super().__init__()
        self.policy = policy
        self.ext = ext          # BalatroPolicy.ext_rows for this net (None = dense head)
        self.k = int(k)
        self.hp = hp
        self.amp_dtype = amp_dtype
        self.autocast_cache = autocast_cache   # must be False under graph capture

    def forward(self, obs_f, obs_i, mask_b, mask_i, ip, aux, r, scal):
        hp = self.hp
        mo = P.obs_dict(obs_f, obs_i)
        mm = P.mask_dict(mask_b, mask_i)
        ma = {"a_type": ip[:, IP_TYPE], "a_sub": ip[:, IP_SUB], "a_ptr": ip[:, IP_PTR],
              "a_ntgt": ip[:, IP_NTGT], "a_tgt": ip[:, IP_TGT:IP_TGT + MAX_TGT]}
        dev = obs_f.device.type
        with torch.autocast(dev, dtype=self.amp_dtype, enabled=self.amp_dtype is not None,
                            cache_enabled=self.autocast_cache), self.policy.with_ext(self.ext):
            e = self.policy.evaluate(mo, mm, ma, k_tokens=None if self.k >= getattr(self.policy, "n_tokens", N_TOKENS) else self.k)
        old_logp, adv, ret, w = aux[:, AUX_LOGP], aux[:, AUX_ADV], aux[:, AUX_RET], aux[:, AUX_W]
        wr = w * r
        logratio = e["logp"].float() - old_logp
        ratio = logratio.exp()
        pg = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - hp.clip_coef, 1 + hp.clip_coef))
        nw = wr.sum().clamp(min=1.0)
        nr = r.sum().clamp(min=1.0)
        pg_loss = (pg * wr).sum() / nw
        v_loss = 0.5 * (((e["value"].float() - ret) ** 2) * r).sum() / nr
        ent = (e["entropy"].float() * wr).sum() / nw
        loss = pg_loss - hp.ent_coef * ent + hp.vf_coef * v_loss
        kl = ((((ratio - 1) - logratio) * wr).sum() / nw)
        cf = ((((ratio - 1).abs() > hp.clip_coef).float() * wr).sum() / nw)
        frac = scal[0]
        stats = torch.stack([pg_loss, v_loss, ent, kl, cf]).detach() * frac
        return loss * frac, stats


# --------------------------------------------------------------------------
# micro-batch planning (identical to the original train_v3 loop)
# --------------------------------------------------------------------------

def _buckets_of(policy) -> tuple:
    """The net's token buckets (`BalatroPolicy.k_buckets`; stand-in modules of tests use the revision 3 / 4 set)."""
    return tuple(getattr(policy, "k_buckets", K_BUCKETS))


def row_cap(micro: int, k: int) -> int:
    """Max rows per micro-batch of bucket k (rows x tokens ~ constant so the
    rare token-heavy micro-batches do not set the peak VRAM)."""
    return max(256, micro * K_BUCKETS[0] // k)


def plan_chunks(ntok_sorted: np.ndarray, micro: int, buckets=K_BUCKETS) -> list[tuple[int, int, int]]:
    """[(m0, m1, k)] over an effective batch sorted by token count ascending. `buckets`: the
    net's token buckets (`policy.k_buckets`; the revision-5 layout has two more)."""
    out, m0, n = [], 0, len(ntok_sorted)
    while m0 < n:
        m1 = min(m0 + micro, n)
        kk = pick_k(int(ntok_sorted[m1 - 1]), buckets)
        cap = row_cap(micro, kk)
        if m1 - m0 > cap:
            m1 = m0 + cap
            kk = pick_k(int(ntok_sorted[m1 - 1]), buckets)
        out.append((m0, m1, kk))
        m0 = m1
    return out


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

class UpdateData:
    """Flat, device-resident rollout rows (row-major over [T*N])."""

    def __init__(self, obs_f, obs_i, mask_b, mask_i, ip, aux, ntok_cpu: np.ndarray):
        self.obs_f, self.obs_i, self.mask_b, self.mask_i = obs_f, obs_i, mask_b, mask_i
        self.ip, self.aux = ip, aux
        self.ntok_cpu = ntok_cpu
        self.total = obs_f.shape[0]
        # rows holding more than BASE_WINDOW hand cards (the ones that need the
        # subset head's extension rows), host-side: the hand block is the first
        # field of the packed float row
        hand_present = obs_f[:, C_PRESENT:MAX_HAND * F_CARD:F_CARD] > 0.5
        self.needy_cpu = (hand_present.sum(1) > BASE_WINDOW).cpu().numpy()

    def save(self, path):
        np.savez(path, **{n: getattr(self, n).cpu().numpy() for n in DATA_KEYS})

    @classmethod
    def load(cls, path, device):
        z = np.load(path)
        t = {n: torch.from_numpy(z[n]).to(device) for n in DATA_KEYS}
        return cls(t["obs_f"], t["obs_i"], t["mask_b"], t["mask_i"], t["ip"], t["aux"],
                   z["ip"][:, IP_NTOK].copy())

    @classmethod
    def from_rollout(cls, b: dict, b_ip, b_logp, b_adv, b_ret, b_valid):
        """b: dict of flattened packed obs/mask tensors; b_adv already normalised."""
        aux = torch.zeros((b_ip.shape[0], N_AUX), dtype=torch.float32, device=b_ip.device)
        aux[:, AUX_LOGP], aux[:, AUX_ADV], aux[:, AUX_RET], aux[:, AUX_W] = b_logp, b_adv, b_ret, b_valid
        return cls(b["obs_f"], b["obs_i"], b["mask_b"], b["mask_i"], b_ip, aux,
                   b_ip[:, IP_NTOK].cpu().numpy())


def gae(st_rew, st_done, vals, next_val, gamma: float, lam: float):
    """-> (adv, ret) [T, N]; the exact recursion of train_v3."""
    T = st_rew.shape[0]
    adv = torch.zeros_like(st_rew)
    last = torch.zeros(st_rew.shape[1], device=st_rew.device)
    for t in reversed(range(T)):
        nonterm = 1.0 - st_done[t]
        nv = next_val if t == T - 1 else vals[t + 1]
        delta = st_rew[t] + gamma * nv * nonterm - vals[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + vals


# --------------------------------------------------------------------------
# the updater
# --------------------------------------------------------------------------

class _Slot:
    """Static input buffers (+ graph) of one K bucket."""

    def __init__(self, k: int, rows: int, device, ext="auto"):
        self.k, self.rows = k, rows
        self.dense = False
        # gather size of this slot's graph (None = dense subset head)
        self.ext = pick_ext(0, rows) if ext == "auto" else ext
        self.inp: dict[str, torch.Tensor] = {}
        self.graph = None          # manual mode
        self.graphed = None        # callable mode: the graphed UpdateNet
        self.device = device


class PPOUpdater:
    """Runs the micro-batches of one effective batch; see module docstring.

    graph: None (eager) | "manual" | "callable".  buckets: which K buckets get
    graphs (the others, and any chunk if capture fails, run eagerly).
    rungs: graph sizes per bucket ("manual" mode only; half as many for K>24):
    ceil(R*j/rungs) rows for j = 1..rungs, R = row_cap(micro, k); a chunk replays the smallest graph that
    holds it, so the ragged chunks of a sorted effective batch waste at most
    R/rungs padding rows (rungs=1: one full-size graph per bucket).
    """

    def __init__(self, policy, hp: Hparams, amp_dtype, device, graph: str | None = None,
                 buckets=K_BUCKETS, log=print, share_pool: bool = True, rungs: int = 8,
                 ext="auto"):
        assert graph in (None, "manual", "callable")
        self.policy, self.hp, self.amp_dtype, self.device = policy, hp, amp_dtype, device
        self.params = [p for p in policy.parameters() if p.requires_grad]
        self.log = log
        self.graph_mode = graph if device.type == "cuda" else None
        self.buckets = tuple(sorted(buckets))
        self.share_pool = share_pool
        self.rungs = max(1, rungs) if graph == "manual" else 1
        self.eager_nets = {k: UpdateNet(policy, k, hp, amp_dtype) for k in _buckets_of(policy)}
        self.dense_chunks = 0         # chunks that needed more extension rows than the graph gathers AND ran the dense head eagerly
        self.dense_graph_chunks = 0   # ... and replayed a dense-head graph
        self.ext_mode = ext           # "auto": row split (pick_ext), None: dense head everywhere
        self.acc = torch.zeros(N_STATS, dtype=torch.float32, device=device)
        self.slots: dict[tuple[int, int], _Slot] = {}   # (k, rows) -> slot
        self._pool = None
        self._static = None
        self._micro_cap = 0
        self._micro = None            # micro-batch size the graphs were captured for
        self._grad_bufs = None        # the p.grad tensors the graphs accumulate into
        self.disabled_reason = ""
        self._callable_captured = False
        self.prof: dict | None = None   # set to {} to collect a synchronised phase breakdown
        self._t = 0.0
        self.stats = {"graph_chunks": 0, "eager_chunks": 0, "pad_rows": 0, "rows": 0}
        if self.graph_mode and getattr(policy, "grad_checkpoint", False):
            self._disable("policy.grad_checkpoint is set (activation checkpointing "
                          "re-runs the forward under backward; not captured)")

    # ---- control -------------------------------------------------------
    def _disable(self, why: str):
        self.log(f"[graph-update] DISABLED -> eager: {why}")
        self.graph_mode = None
        self.disabled_reason = why
        self.release()

    def release(self):
        for s in self.slots.values():
            if s.graph is not None:
                s.graph.reset()             # drop the graph's hold on the pool now
            s.graph = s.graphed = None
        self.slots.clear()
        self._pool = None
        self._static = None
        self._micro = None
        import gc
        gc.collect()
        if self.device.type == "cuda":
            # Root cause of the "re-capture leaks ~0.35 GB per cycle" problem: every
            # graph capture makes cuBLAS allocate a workspace (~37 MB) from the
            # capture's memory pool, and the process-wide (handle, stream) workspace
            # map keeps it alive after CUDAGraph.reset(), so the old pool can never
            # be freed. Dropping the map frees them (the next eager GEMM re-creates
            # its own workspace lazily; graphs captured elsewhere, e.g. the acting
            # graphs, only lose a scratch buffer whose pool is never reused).
            clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if clear is not None:
                clear()
            torch.cuda.empty_cache()

    @property
    def active(self) -> bool:
        return self.graph_mode is not None

    # ---- gradients -----------------------------------------------------
    def zero_grads(self):
        if self.graph_mode and self.slots:
            # manual: the graphs accumulate into these exact tensors (addresses
            # are baked in). callable: with grad=None autograd would STEAL the
            # graph's static grad output as p.grad and the next replay would
            # overwrite it; an existing buffer is always accumulated into.
            # Either way: keep the tensors, zero in place (never set_to_none).
            torch._foreach_zero_([p.grad for p in self.params])
        else:
            for p in self.params:
                p.grad = None
        self.acc.zero_()

    def _attach_grad_buffers(self):
        """The graphs write into the grad tensors that existed at capture; if
        someone since set p.grad = None (optimizer.zero_grad() defaults to that)
        or replaced it, put the captured buffers back."""
        for p, g in zip(self.params, self._grad_bufs):
            if p.grad is not g:
                p.grad = g

    def _ensure_grad_buffers(self):
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

    # ---- capture -------------------------------------------------------
    def _sample_rows(self, data: UpdateData, k: int, n: int) -> torch.Tensor:
        """n real rows with <= k tokens (repeated if the rollout has fewer)."""
        ok = np.nonzero(data.ntok_cpu <= k)[0]
        if len(ok) == 0:
            ok = np.argsort(data.ntok_cpu, kind="stable")[:n]
        sel = ok[np.arange(n) % len(ok)]
        return torch.as_tensor(sel, device=self.device)

    def _alloc_static(self, data: UpdateData, k: int, rows: int, ext="mode") -> _Slot:
        """Slot whose inputs are prefix views of ONE shared set of static
        buffers (sized for the largest graph; graphs of different K / size are
        replayed one at a time, so they can alias)."""
        if self._static is None:
            n = self._micro_cap
            self._static = {nm: torch.empty((n,) + tuple(getattr(data, nm).shape[1:]),
                                            dtype=getattr(data, nm).dtype, device=self.device)
                            for nm in DATA_KEYS}
            self._static["r"] = torch.ones(n, dtype=torch.float32, device=self.device)
            self._static["scal"] = torch.full((1,), 0.25, dtype=torch.float32, device=self.device)
        s = _Slot(k, rows, self.device, self.ext_mode if ext == "mode" else ext)
        s.dense = ext is None
        idx = self._sample_rows(data, k, rows)
        for nm in DATA_KEYS:
            torch.index_select(getattr(data, nm), 0, idx, out=self._static[nm][:rows])
            s.inp[nm] = self._static[nm][:rows]
        s.inp["r"] = self._static["r"][:rows]
        s.inp["scal"] = self._static["scal"]
        return s

    def ensure_captured(self, data: UpdateData, micro: int):
        """(Re)capture the graphs for this micro-batch size. Must be called at
        the START of an effective batch (capture warm-up touches p.grad)."""
        if not self.active or self._micro == micro:
            return
        if self.graph_mode == "callable" and self._callable_captured:
            # make_graphed_callables returns no handle to free its graphs/pools:
            # re-capturing for a new micro-batch size would leak the old ones
            self._disable("callable mode cannot re-capture after a micro-batch change "
                          "(its graph memory cannot be released); use --graph-mode manual")
            return
        self.release()
        self._micro_cap = micro
        t0 = time.perf_counter()
        try:
            self._ensure_grad_buffers()
            if self.graph_mode == "manual":
                self._pool = torch.cuda.graph_pool_handle() if self.share_pool else None
            first = True
            # biggest first: later (smaller) captures then fit inside blocks the
            # shared pool already holds instead of fragmenting it
            todo = sorted(((k, rows) for k in self.buckets for rows in self.rung_sizes(micro, k)),
                          key=lambda kr: -kr[0] * kr[1])
            for k, rows in todo:
                slot = self._alloc_static(data, k, rows)
                if self.graph_mode == "manual":
                    self._capture_manual(slot, warmup=3 if first else 0)
                else:
                    self._capture_callable(slot)
                    self._callable_captured = True
                first = False
                self.slots[(k, rows)] = slot
            if self.device.type == "cuda":
                torch.cuda.empty_cache()     # warm-up blocks: do not stay reserved (= committed)
            torch.cuda.synchronize()
            self._micro = micro
            self._grad_bufs = [p.grad for p in self.params]
            self.zero_grads()
            self.log(f"[graph-update] captured {self.graph_mode} graphs for micro={micro}, "
                     f"{len(self.slots)} graphs {tuple(self.slots)} "
                     f"in {time.perf_counter() - t0:.1f}s")
        except torch.OutOfMemoryError:
            self.release()
            raise
        except Exception as e:  # noqa: BLE001 - any capture problem -> eager, loudly
            self._disable(f"capture failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")

    def _args(self, s: _Slot):
        return tuple(s.inp[n] for n in DATA_KEYS + ("r", "scal"))

    def rungs_for(self, k: int) -> int:
        """Graph sizes for bucket k: the token-heavy buckets are rare (a few
        percent of rows at most on trained nets) and every graph costs ~35 MB of
        cuBLAS workspace, so they get half as many."""
        return self.rungs if k <= 24 else max(1, self.rungs // 2)

    def rung_sizes(self, micro: int, k: int) -> list[int]:
        # a chunk never has more than `micro` rows (row_cap's floor of 256 would
        # otherwise size graphs beyond the static buffers when micro < 256)
        R, nr = min(row_cap(micro, k), micro), self.rungs_for(k)
        up8 = lambda x: -(-x // 8) * 8          # noqa: E731  (multiples of 8: tidy GEMM shapes)
        return sorted({min(R, up8(-(-(R * j) // nr))) for j in range(1, nr + 1)})

    def _slot_for(self, k: int, n: int):
        """Smallest captured graph of bucket k with >= n rows, or None."""
        best = None
        for s in self.slots.values():
            if not s.dense and s.k == k and s.rows >= n and (best is None or s.rows < best.rows):
                best = s
        return best

    def _dense_slot(self, data: UpdateData, k: int, n: int, capture: bool):
        """Smallest dense-head graph of bucket k with >= n rows (the rung sizes
        of the plain graphs), captured now if `capture` and not yet there; None
        when absent (callable mode, or `capture` False)."""
        if self.graph_mode != "manual":
            return None
        rows = next((r for r in self.rung_sizes(self._micro, k) if r >= n), None)
        if rows is None:
            return None
        key = (k, rows, "dense")
        if key not in self.slots and capture:
            slot = self._alloc_static(data, k, rows, ext=None)
            self._capture_manual(slot, warmup=0)
            self.slots[key] = slot
            self.log(f"[graph-update] captured dense-head graph {key} "
                     f"({sum(1 for t in self.slots if len(t) == 3)} dense graphs)")
        return self.slots.get(key)

    def _choose(self, data: UpdateData, eff, k: int, m0: int, m1: int, capture: bool = False):
        """(graph slot or None for eager, needy rows) of one planned chunk.
        A chunk with more rows holding > 8 cards than its plain graph gathers
        (padding rows copy row m0) gets the dense-head graph of that shape."""
        sl = self._slot_for(k, m1 - m0)
        n_ne = int(data.needy_cpu[eff[m0:m1]].sum())
        if sl is not None and sl.ext is not None:
            n_pad = sl.rows - (m1 - m0)
            if n_ne + n_pad * int(data.needy_cpu[eff[m0]]) > sl.ext:
                sl = self._dense_slot(data, k, m1 - m0, capture)
                if not capture:
                    if sl is None:
                        self.dense_chunks += 1          # eager dense head
                    else:
                        self.dense_graph_chunks += 1    # replays a dense-head graph
        return sl, n_ne

    def _split_needy(self, data: UpdateData, eff, plan, micro: int):
        """(eff, plan) with the rows holding > 8 cards grouped into their own
        chunks when some chunk of `plan` has more of them than a plain graph
        gathers (see the module docstring). Unchanged otherwise."""
        needy = data.needy_cpu[eff]
        if not needy.any():
            return eff, plan
        over = False
        for (m0, m1, k) in plan:
            sl = self._slot_for(k, m1 - m0)
            e = sl.ext if sl is not None else pick_ext(0, m1 - m0)
            if e is not None and int(needy[m0:m1].sum()) > e:
                over = True
                break
        if not over:
            return eff, plan
        a, b = eff[~needy], eff[needy]
        plan_a = plan_chunks(data.ntok_cpu[a], micro, _buckets_of(self.policy))
        plan_b = [(m0 + len(a), m1 + len(a), k) for (m0, m1, k) in plan_chunks(data.ntok_cpu[b], micro, _buckets_of(self.policy))]
        return np.concatenate([a, b]), plan_a + plan_b

    def _capture_manual(self, s: _Slot, warmup: int = 3):
        """warmup > 0: that many full-size warm-up iterations (first capture);
        0: one iteration on a small row prefix (the warm-up of a full-size
        graph would allocate its activations OUTSIDE the shared pool)."""
        net = UpdateNet(self.policy, s.k, self.hp, self.amp_dtype, autocast_cache=False, ext=s.ext)
        args = self._args(s)

        def step(a=args):
            loss, st = net(*a)
            loss.backward()
            self.acc.add_(st)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            if warmup > 0:
                for _ in range(warmup):
                    step()
            else:
                n = min(s.rows, 256)
                step(tuple(a[:n] if i < len(DATA_KEYS) + 1 else a for i, a in enumerate(args)))
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()      # the warm-up's cached blocks must not sit next to the graph's pool
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):
            step()
        s.graph = g

    def _capture_callable(self, s: _Slot):
        net = UpdateNet(self.policy, s.k, self.hp, self.amp_dtype, autocast_cache=False, ext=s.ext)
        s.graphed = torch.cuda.make_graphed_callables(net, self._args(s))

    def _tick(self, name: str):
        if self.prof is not None:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.prof[name] = self.prof.get(name, 0.0) + now - self._t
            self._t = now

    # ---- one effective batch ---------------------------------------------
    def accumulate(self, data: UpdateData, eff: np.ndarray, micro: int,
                   plan: list | None = None) -> torch.Tensor:
        """Zero the grads, run every micro-batch of the effective batch `eff`
        (row indices, already sorted by token count ascending), leaving the
        summed gradient in p.grad. Returns the (N_STATS,) device accumulator
        [pi, v, ent, kl, cf] (reading it syncs). Raises torch.OutOfMemoryError
        untouched so the caller can halve `micro`. `plan` (tests): explicit
        [(m0, m1, k)] instead of plan_chunks()."""
        if self.active:
            self.ensure_captured(data, micro)
        use_graph = self.active and self._micro == micro
        if use_graph:
            self._attach_grad_buffers()
        if plan is None:
            plan = plan_chunks(data.ntok_cpu[eff], micro, _buckets_of(self.policy))
            if self.ext_mode == "auto":
                eff, plan = self._split_needy(data, eff, plan, micro)
        if use_graph and self.ext_mode == "auto" and self.graph_mode == "manual":
            # dense-head graphs this batch needs: captured here, before any
            # gradient is accumulated (the capture's warm-up step writes p.grad)
            try:
                for (m0, m1, k) in plan:
                    self._choose(data, eff, k, m0, m1, capture=True)
            except torch.OutOfMemoryError:
                raise
            except Exception as e:  # noqa: BLE001
                self._disable(f"dense-head capture failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
                use_graph = False
        self.zero_grads()
        n_eff = len(eff)
        try:
            self._run_plan(data, eff, plan, n_eff, use_graph)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001
            if not use_graph:
                raise
            self._disable(f"replay failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            self.zero_grads()
            self._run_plan(data, eff, plan, n_eff, False)
        return self.acc

    def _run_plan(self, data, eff, plan, n_eff, use_graph):
        dev = self.device
        if self.prof is not None:
            torch.cuda.synchronize()
            self._t = time.perf_counter()
        # --- host plan -> two pinned buffers -> two async H2D copies
        sizes, graphed, dense = [], [], []
        for (m0, m1, k) in plan:
            if use_graph:
                sl, n_ne = self._choose(data, eff, k, m0, m1)
            else:
                sl, n_ne = None, int(data.needy_cpu[eff[m0:m1]].sum())
            graphed.append(sl)
            dense.append(n_ne)
            sizes.append(sl.rows if sl is not None else m1 - m0)
        tot = int(sum(sizes))
        idx_h = torch.empty(tot, dtype=torch.int64, pin_memory=dev.type == "cuda")
        rs_h = torch.zeros(tot + len(plan), dtype=torch.float32, pin_memory=dev.type == "cuda")
        ih, rh = idx_h.numpy(), rs_h.numpy()
        o = 0
        for ci, ((m0, m1, k), sz) in enumerate(zip(plan, sizes)):
            n = m1 - m0
            ih[o:o + n] = eff[m0:m1]
            ih[o + n:o + sz] = eff[m0]            # padding rows: copies of a real row
            rh[o:o + n] = 1.0
            rh[tot + ci] = n / n_eff              # frac, python-double division as before
            o += sz
        idx_d = idx_h.to(dev, non_blocking=True)
        rs_d = rs_h.to(dev, non_blocking=True)
        self._tick("plan+h2d")
        o = 0
        for ci, ((m0, m1, k), sz) in enumerate(zip(plan, sizes)):
            idx = idx_d[o:o + sz]
            r = rs_d[o:o + sz]
            scal = rs_d[tot + ci:tot + ci + 1]
            if graphed[ci] is not None:
                s = graphed[ci]
                for n in DATA_KEYS:
                    torch.index_select(getattr(data, n), 0, idx, out=s.inp[n])
                s.inp["r"].copy_(r)
                s.inp["scal"].copy_(scal)
                self._tick("gather")
                if self.graph_mode == "manual":
                    s.graph.replay()
                else:
                    loss, st = s.graphed(*self._args(s))
                    loss.backward()
                    self.acc.add_(st)
                self._tick("graph fwd+bwd")
                self.stats["graph_chunks"] += 1
                self.stats["pad_rows"] += sz - (m1 - m0)
            else:
                args = [getattr(data, n).index_select(0, idx) for n in DATA_KEYS] + [r, scal]
                self._tick("gather")
                net = self.eager_nets[k]
                # eager chunks: the split head when this chunk's needy rows fit its gather
                e_ = pick_ext(0, m1 - m0) if self.ext_mode == "auto" else None
                net.ext = e_ if (e_ is not None and dense[ci] <= e_) else None
                loss, st = net(*args)
                loss.backward()
                self.acc.add_(st)
                self._tick("eager fwd+bwd")
                self.stats["eager_chunks"] += 1
            self.stats["rows"] += m1 - m0
            o += sz


# --------------------------------------------------------------------------
# reference: the pre-graph loop (kept for tests / benchmarks)
# --------------------------------------------------------------------------

def legacy_accumulate(policy, data: UpdateData, eff: np.ndarray, micro: int, hp: Hparams,
                      amp_dtype, device) -> list[float]:
    """train_v3's original micro-batch loop for ONE effective batch (same
    expressions, same per-micro-batch `.item()` syncs, grads via set_to_none).
    Returns [pi, v, ent, kl, cf] for the effective batch."""
    for p in policy.parameters():
        p.grad = None
    acc = dict(pi=0.0, v=0.0, ent=0.0, kl=0.0, cf=0.0)
    b_logp, b_adv = data.aux[:, AUX_LOGP], data.aux[:, AUX_ADV]
    b_ret, b_valid = data.aux[:, AUX_RET], data.aux[:, AUX_W]
    m0 = 0
    while m0 < len(eff):
        mi = eff[m0:m0 + micro]
        kk = pick_k(int(data.ntok_cpu[mi].max()), _buckets_of(policy))
        cap = max(256, micro * K_BUCKETS[0] // kk)
        if len(mi) > cap:
            mi = mi[:cap]
            kk = pick_k(int(data.ntok_cpu[mi].max()), _buckets_of(policy))
        idx = torch.as_tensor(mi, device=device)
        mo = P.obs_dict(data.obs_f[idx], data.obs_i[idx])
        mm = P.mask_dict(data.mask_b[idx], data.mask_i[idx])
        mip = data.ip[idx]
        ma = {"a_type": mip[:, IP_TYPE], "a_sub": mip[:, IP_SUB], "a_ptr": mip[:, IP_PTR],
              "a_ntgt": mip[:, IP_NTGT], "a_tgt": mip[:, IP_TGT:IP_TGT + MAX_TGT]}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            e = policy.evaluate(mo, mm, ma, k_tokens=None if kk >= getattr(policy, "n_tokens", N_TOKENS) else kk)
        w = b_valid[idx]
        logratio = e["logp"].float() - b_logp[idx]
        ratio = logratio.exp()
        madv = b_adv[idx]
        pg = torch.max(-madv * ratio,
                       -madv * torch.clamp(ratio, 1 - hp.clip_coef, 1 + hp.clip_coef))
        frac = len(mi) / len(eff)
        nw = w.sum().clamp(min=1.0)
        pg_loss = (pg * w).sum() / nw
        v_loss = 0.5 * ((e["value"].float() - b_ret[idx]) ** 2).mean()
        ent = (e["entropy"].float() * w).sum() / nw
        loss = pg_loss - hp.ent_coef * ent + hp.vf_coef * v_loss
        (loss * frac).backward()
        with torch.no_grad():
            acc["pi"] += frac * pg_loss.item()
            acc["v"] += frac * v_loss.item()
            acc["ent"] += frac * ent.item()
            acc["kl"] += frac * ((((ratio - 1) - logratio) * w).sum() / nw).item()
            acc["cf"] += frac * (((ratio - 1).abs() > hp.clip_coef).float() * w).sum().item() / nw.item()
        m0 += len(mi)
    return [acc[k] for k in STAT_NAMES]


# --------------------------------------------------------------------------
# rollout collection (tests / benchmarks)
# --------------------------------------------------------------------------

@torch.no_grad()
def collect_rollout(policy, device, amp_dtype, n_envs: int = 256, steps: int = 80,
                    warmup: int = 200, seed: int = 0, env_cfg: dict | None = None,
                    threads: int = 4, gamma: float = 0.999, lam: float = 0.95):
    """Play `warmup + steps` steps with the stochastic policy in the v4 env and
    return the last `steps` as an UpdateData (advantages computed and
    normalised exactly like train_v3). Seeds are deterministic."""
    import balatro_env as be
    from policy import FP_LOGP, FP_VALUE
    cfg = {"unlock_mode": "random", "stake": 1, "obs_version": 4, "auto_order": True}
    cfg.update(env_cfg or {})
    vec = be.BalatroVecEnv(n_envs, cfg, threads=threads)
    host, arrays = P.alloc_buffers(n_envs)
    vec.bind_buffers(arrays)
    vec.reset_arrays([seed * 100003 + i for i in range(n_envs)])
    torch.manual_seed(seed)
    st = {k: torch.zeros((steps,) + tuple(host[k].shape), dtype=host[k].dtype, device=device)
          for k in PACKED_KEYS}
    st_ip = torch.zeros((steps, n_envs, IP_COLS), dtype=torch.int64, device=device)
    st_fp = torch.zeros((steps, n_envs, 3), dtype=torch.float32, device=device)
    st_rew = torch.zeros((steps, n_envs), device=device)
    st_done = torch.zeros((steps, n_envs), device=device)

    def act():
        dev = {k: host[k].to(device) for k in PACKED_KEYS}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None,
                            cache_enabled=False):
            return dev, *policy.act_packed(P.obs_dict(dev["obs_f"], dev["obs_i"]),
                                           P.mask_dict(dev["mask_b"], dev["mask_i"]), False)

    for t in range(warmup + steps):
        dev, ip, fp = act()
        ipn = ip.cpu().numpy()
        vec.step_arrays(np.ascontiguousarray(ipn[:, IP_TYPE]), np.ascontiguousarray(ipn[:, IP_SUB]),
                        np.ascontiguousarray(ipn[:, IP_PTR]),
                        np.ascontiguousarray(ipn[:, IP_TGT:IP_TGT + MAX_TGT]),
                        np.ascontiguousarray(ipn[:, IP_NTGT]))
        if t >= warmup:
            i = t - warmup
            for k in PACKED_KEYS:
                st[k][i].copy_(dev[k])
            st_ip[i].copy_(ip)
            st_fp[i].copy_(fp)
            st_rew[i].copy_(torch.from_numpy(arrays["reward"]))
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            st_done[i].copy_(torch.from_numpy(done.astype(np.float32)))
    _, _, fp_next = act()
    vals = st_fp[:, :, FP_VALUE]
    adv, ret = gae(st_rew, st_done, vals, fp_next[:, FP_VALUE], gamma, lam)
    b = {k: v.flatten(0, 1) for k, v in st.items()}
    b_ip = st_ip.flatten(0, 1)
    b_valid = b_ip[:, IP_VALID].float()
    b_adv = adv.flatten()
    nv = b_valid.sum().clamp(min=1.0)
    mean = (b_adv * b_valid).sum() / nv
    std = (((b_adv - mean) ** 2 * b_valid).sum() / nv).sqrt()
    b_adv = (b_adv - mean) / (std + 1e-8)
    return UpdateData.from_rollout(b, b_ip, st_fp[:, :, FP_LOGP].flatten(), b_adv,
                                   ret.flatten(), b_valid)
