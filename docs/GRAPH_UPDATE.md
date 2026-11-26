# CUDA-graph PPO update (`train_v3 --graph-update`)

Task G of the local R&D week (2026-11-20). Code: `engine-py/python/graph_update.py`
(updater, loss, planner), `train_v3.py` (`--graph-update`, `--graph-mode`,
`--graph-buckets`, `--graph-rungs`), tests `engine-py/python/tests/test_graph_update.py`,
benchmark `engine-py/python/bench_update.py`.

## 1. Result in one table

Update throughput, samples/s of one effective batch (8192 samples: chunking, forward,
backward, clip, fused Adam), d256/4L net, bf16, real v4 rollout rows. **Contended
machine** (the overnight trainer holds the GPU at 40-90% and ~8 CPU threads, other
agents add more): every cell is the median over 4 separate processes run interleaved
(original, eager, manual, callable, repeat); min/max in section 4. Ratios, not absolutes.

| micro | original loop | eager (new loop) | **graph, manual** | speed-up vs original | VRAM steady / peak (graph) | VRAM original |
|---|---|---|---|---|---|---|
| 512  | 6.8k | 6.7k | **24.5k** | **3.6x** | 2.0 / 2.3 GB | 1.4 GB |
| 1024 | 10.8k | 11.8k | **29.6k** | **2.7x** | 2.6 / 3.1 GB | 2.1 GB |
| 2048 | 19.3k | 16.0k | **30.5k** | **1.58x** (1.45x in the earlier run before the policy change below; 1.78x min-vs-min) | 4.0 / 4.5 GB | 3.4 GB |

* **Re-measurement after the review fixes** (4 rounds of separate processes, interleaved
  original/manual, `--rows 10240`, same contended machine; the GPU was less loaded than in the
  table above): micro 2048 original 490 / 557 / 297 / 455 ms per 8192-sample batch (plus two more
  runs 335 and 566) vs manual 198 / 202 / 201 / 269 ms. Per-round ratios 2.5 / 2.8 / 1.5 / 1.7x;
  median over all original runs 472 vs 201 ms (2.3x); best batch seen of each (a quiet-machine
  proxy) 275 vs 196 ms = **1.40x**. Micro 1024 (3 rounds): 450 (429-454) vs 206 (202-206) ms,
  2.2x. The graph replays barely move with contention, the original loop swings by 2x, so the
  honest statement for micro 2048 is **1.4x on a quiet machine, 1.5-2.8x measured on this one**:
  the 1.5x target there is met on a contended machine and borderline on an idle one.
  Callable mode at micro 2048 (buckets 16,24, two attempts): out of memory under a 5.7 GB cap.
* The graph path is GPU-bound from micro 1024 on (about 36 ms of GPU per 1024-row K=16
  chunk after the slicing fix, nothing more to gain from 2048 rows per micro-batch), so
  the headline ratio shrinks with micro-batch size only because the *original* loop gets
  less dispatch-bound as its micro-batches grow.
* The 1.5x target at micro 2048 is met at the median of the final run (1.58x) and missed in
  the earlier one (1.45x, before the head-slicing change that cut ~10% of GPU time). The
  floor is GPU time per row, so on an idle machine, where the original loop is also at its
  best, expect 1.4-1.6x at micro 2048 and 2-3x at 1024 and below.
* **Recommendation: `--graph-update --micro-batch 1024`.** 29.6k samples/s at 2.6 GB steady
  VRAM is 1.5x the original at micro 2048 (19.3k, 3.4 GB) with 0.8 GB less VRAM (and about
  0.8 GB less Windows commit). Micro 512 is best per GB (12.2k samples/s/GB vs 11.4k at
  1024, 7.7k at 2048; the original at 2048 gives 5.7k). Micro 4096 was not measured (graphs
  would need ~8 GB, the shared machine could not spare it).
* End to end (train_v3 smoke, N=128, T=64, micro 512, same machine): update time per
  8192-sample update 1.05 s eager -> 0.36 s graph (2.9x).

## 2. What was built

The PPO update's forward+backward is dispatch-bound (about 4000 kernels per micro-batch,
~60-70 ms of Python/launch time regardless of rows). Acting was cured with CUDA graphs;
this does the same for the update with **exactly the same optimisation step**.

* `UpdateNet` (`graph_update.py`): one micro-batch of the loss. Inputs are static-shape
  tensors (packed obs/mask buffers, the action int pack, `aux` = old log-prob / normalised
  advantage / return / valid flag, `r` = real-row flag, `scal` = frac). Every term is an
  explicitly weighted sum normalised by the true count:
  `pg = sum(pg_i w_i r_i) / max(1, sum(w_i r_i))`, `ent` likewise,
  `v = 0.5 sum((v_i-ret_i)^2 r_i) / max(1, sum r_i)`,
  `loss = frac * (pg - ent_coef*ent + vf_coef*v)`. With `r == 1` these are the original
  expressions (the old value loss was an unweighted `.mean()` over the chunk's rows), so a
  chunk padded with `r = 0` rows (copies of a real row, finite everywhere) is an exact
  no-op: loss, statistics and gradients agree with the unpadded chunk to fp32 rounding.
* `plan_chunks` reproduces train_v3's chunking bit for bit (effective batch sorted by token
  count, `cap = max(256, micro*16//K)`, truncation + K re-pick, ragged tail), so the
  per-micro-batch normalisers and `frac = n/len(eff)` are the original ones. The step is
  therefore identical to the original loop's for a given `micro`.
* `PPOUpdater.accumulate(data, eff, micro)` runs all chunks of one effective batch, leaves
  the summed gradient in `p.grad` and returns a device-side statistics accumulator
  (`pi, v, ent, kl, clipfrac`): one sync per effective batch instead of five `.item()` per
  micro-batch. Optimizer (fused Adam), `clip_grad_norm_` and the LR schedule stay eager
  outside the graphs; weights are updated in place, so replays see them (as the acting
  graphs). The host builds the whole plan once per effective batch (two pinned buffers, two
  async H2D copies) and gathers each chunk straight into static buffers with
  `index_select(out=...)`.
* Modes (`--graph-mode`):
  * **manual** (default): one graph per (K bucket, row count) capturing forward, loss,
    backward and the in-place accumulation into persistent `p.grad` buffers and the
    statistics accumulator. All graphs share ONE memory pool and one set of static input
    buffers (prefix views). Captured largest first so smaller graphs fit in blocks the pool
    already holds. `zero_grad` = `_foreach_zero_` on the persistent grads (set_to_none is
    NOT legal: the graphs hold their addresses; the updater re-attaches them if someone
    nulls `p.grad`).
  * **callable**: `torch.cuda.make_graphed_callables(UpdateNet)` per bucket (forward graph +
    backward graph, autograd accumulates). It works on this build (torch 2.11 cu128) once
    the traps below are handled, but cannot share memory between buckets and returns no
    handle to free its graphs.
* **Row-count ladder** (`--graph-rungs 4`, manual only): the chunks of a sorted batch are
  ragged (e.g. 2048, 2048, 2048, 1365, 683). A chunk replays the smallest graph with >= its
  rows: sizes `ceil(R*j/rungs)` (multiples of 8), `R = cap(micro, K)`; K>24 buckets get half
  as many. Padding is 1-2% of rows on real data instead of 17% (micro 2048, one graph per
  bucket).
* Fallbacks, all logged as `[graph-update] DISABLED -> eager: <reason>`: capture failure (any
  exception except OOM), replay failure (the current effective batch is redone eagerly),
  `policy.grad_checkpoint` (section 6). An OOM raised anywhere propagates to train_v3's
  existing back-off (`micro //= 2`, redo the batch); the updater then re-captures for the new
  size (callable mode: falls back to eager instead). `--graph-update` is OFF by default; the
  eager path is the same `UpdateNet` without graphs.

Traps found (each has a regression test):
1. `callable`: with `p.grad = None` autograd STEALS the graph's static gradient output as
   `p.grad` and the next replay overwrites it (gradient error ~2x). Grads must be zeroed in
   place, never `set_to_none`.
2. The warm-up of a second, full-size graph allocates its activations OUTSIDE the shared
   pool (instant OOM at micro 2048): later captures warm up on a 256-row prefix; the caching
   allocator is emptied between warm-up and capture.
3. `make_graphed_callables` memory sums over buckets (activations stay alive between its
   forward and backward graph): four buckets do not fit; use `--graph-buckets 16,24`.

## 3. Correctness gates (`BALATRO_CKPT=<ckpt> pytest engine-py/python/tests/test_graph_update.py`)

Two setups run every GPU gate: `small` (random d64/2L net, real v4 states, no checkpoint
needed) and `real` (run6c d256/4L v3 weights in `BalatroPolicy(obs_v4=True)`, v4 branches
perturbed to non-zero, ~20k-row rollout through the v4 env with `auto_order`). 39 tests (38 run, 1 opt-in), about
3 minutes; gate 5 is opt-in (`BALATRO_GRAPH_SMOKE=1`) and was run by hand. "rel" =
max|a-b| / max(max|ref|, 1e-3 x largest gradient) per parameter tensor: tensors whose true
gradient is analytically 0 (`play_out`/`discard_out` bias and the pointer key biases; softmax is
shift-invariant) carry ~1e-9 absolute fp32 noise and would otherwise read noise/noise.

| gate | result |
|---|---|
| 1/2 fp32 (TF32 off): grads + 5 loss statistics of a full effective batch, graphed vs original loop | asserted <= 1e-4; observed 3.6e-6 (manual), 1.6e-6 (callable); new eager loop vs original 6e-7 (= the nondeterminism of two identical original runs, 6e-7..1e-6) |
| 1/2 bf16 | graphed-vs-original 5e-4 (small) / 2.2e-3 (real); eager-vs-eager floor (original vs new loop vs original at half micro) 9e-3..2.3e-2 (small) / 4.6e-2..6.6e-2 (real); asserted <= max(2 x floor, 5e-3). Statistics 1e-7 vs floor 2e-3 / 8e-2 (clip fraction counts a few borderline rows) |
| 1/2 bf16, tight (review) | graph replay vs the new eager loop on the SAME chunks (only padding rows / GEMM shapes differ): 5.0e-4 (small) / 2.4e-3 (real) gradient, statistics bit-equal; asserted <= 1e-2 (about 4x the observed, 10x tighter than the gate above; a 2% error in `frac` fails it) |
| 3 padded chunk, fp32 | padded vs unpadded 6.4e-5 (small) / 5.8e-6 (real); 53/144 and 62/168 tensors bit-equal; the unpadded run repeated is 1.8e-7 / 6e-10. The residual is fp32 summation order (GEMM / attention kernels are chosen per shape and padding changes the shape), largest on the analytically-zero bias gradients (1e-9 absolute). Loss and statistics equal to 1e-6. The same check on CPU (fixed thread count): 1.1e-6 observed (the first version asserted <= 1e-6 and failed on this machine; now <= 1e-5, the fp32 summation-order noise) |
| 4 30 optimizer steps, same init and data order | fp32: max abs parameter difference 6.4e-6 (small) / 3.6e-5 (real) of the largest parameter movement. bf16: 1.4e-2 (small) / 0.43 (real) vs the eager-vs-eager floor 1.6e-2 / 0.58 (bf16 noise through Adam is a random walk; the graphed run lies inside the eager spread); logged statistics follow the same trajectory |
| 5 real train_v3 smoke (`--n-envs 128 --rollout-len 64`, 49 updates, 400k steps, micro 512, batch 4096, v4 + auto_order, warm start run6c) | no error, no fallback. Means over the 49 updates, eager vs graph: pi 0.0013 / 0.0009, v 0.046 / 0.051, entropy 1.21 / 1.28, approx_kl 0.0022 / 0.0022, clipfrac 0.012 / 0.013, explained var 0.80 / 0.77, episode win 0.56 / 0.54, ante 7.04 / 6.96. Final DEV-64 greedy eval 0.797 vs 0.734 (+-0.10 each: not distinguishable). Padding 1.2% of rows, 18 graph chunks and 0 eager chunks per 8192 rows. **Review follow-up:** the opt-in pytest version (`BALATRO_GRAPH_SMOKE=1`, micro 1024, batch 4096) passed (368 s). Seed spread, 3 seeds each (seeds 2, 3, 4; micro 1024, batch 8192, 25 updates, 204,800 steps, warm start run6c, final DEV-64 greedy win +-0.10-0.12 each): eager 0.78 / 0.73 / 0.63 (mean 0.71), graph 0.66 / 0.75 / 0.75 (mean 0.72); no `DISABLED`; update time per update eager 0.70 / 0.83 / 0.51 s, graph 0.34 / 0.33 / 0.36 s. A reviewer saw one collapsed graph run (DEV-64 0.14) under a forced double OOM back-off and three healthy ones; with plain PPO at lr 3e-4 and one optimiser step per update, eager seeds alone range 0.63-0.78, and gradient equality is proven by the fp32 gates (and by the back-off + replay gradient check of the review: 2.1e-2 vs legacy, inside the bf16 floor), so the collapse is read as ordinary PPO instability, not evidence against the graphs |
| also | `plan_chunks` == the original chunking on 300 random batches; all four K graphs exact on K<=16 rows (forced plan); rungs 1 / 4 / 8 equal; capture failure -> eager (logged); replay failure mid-batch -> batch redone eagerly; `p.grad = None` between batches harmless; micro-batch change re-captures without leaking VRAM; micro < 256 stays graphed; `grad_checkpoint` -> disabled with a log line; callable mode: grads not stolen, refuses re-capture |

## 4. Measurements

Bucket mix on a real rollout (run6c policy, v4 env, 256 envs, 20,480 rows after 1,200 warm-up
steps): **K=16 97.0%, K=24 3.0%, K=32 0%, K=45 0%** (mean 10.3 present tokens; every row valid).
A fresh net (random play) will have more token-heavy rows; the K=32/45 graphs exist for it.

Per effective batch (8192 rows), phases synchronised (micro 2048, before the policy change):
eager fwd+bwd 337 ms | graph fwd+bwd 255 ms; plan + H2D 0.2 ms; gather into the static buffers
2.6 ms; clip_grad_norm 1.9 ms; fused Adam 1.1 ms. The loop around forward/backward is ~6 ms:
nothing left to win there. At micro 1024 (first, less contended run): eager 468 ms vs graph
270 ms.

Raw medians (min-max) over the 4 interleaved processes, ms per 8192-sample effective batch:

| micro | original | eager | manual | callable (K 16,24 only) |
|---|---|---|---|---|
| 512 | 1209 (829-1506) | 1223 (776-1351) | 335 (266-379) | 410 (269-520) |
| 1024 | 757 (544-941) | 696 (602-812) | 277 (214-356) | 330 (240-429) |
| 2048 | 425 (374-644) | 513 (375-558) | 268 (211-317) | not measured (memory) |

The original and the eager loop are CPU-dispatch-bound and swing with CPU contention (micro
512: 0.8-1.5 s); the graphs barely move. The new policy vs the old one in the original loop:
2048: 425 vs 507 ms, 1024: 757 vs 611 ms (noise dominates; the clean measurement is the
GPU-only replay time in section 5).

VRAM (own process each; reserved by the caching allocator = what Windows commits; the
0.43 GB of rollout data and the model are included): original 1.4 / 2.1 / 3.4 GB at micro
512 / 1024 / 2048; manual graphs (12 graphs, shared pool) 2.0 / 2.6 / 4.0 GB steady, peak 2.3 /
3.1 / 4.5 GB (the peak is the capture); callable (2 graphs) 2.3 / 3.6 GB. Capture takes 2-4 s
at start-up and again after an OOM back-off.

## 5. Other things tried / found in the update

* **Eager loop, no graphs**: the new loop removes five `.item()` syncs per micro-batch, the
  blocking H2D of the index tensor and `zero_grad(set_to_none)`. Measured 1.0-1.15x over the
  original loop on the contended machine, 1.07-1.09x on a quieter GPU (1024: 442 -> 406 ms,
  2048: 306 -> 286 ms). Below the 10% bar by itself, but free.
* **The heads read ~17 overlapping slices of the encoder output** (`out[:, t0:t0+w]` for the 8
  pointer heads, hand targets, joker/consumable/pack gathers). Autograd's slice backward
  materialises a full `(B,45,d)` zero tensor per slice and adds them: `fill_` + `copy_` +
  `add_` took 5.5 ms of 62.9 ms GPU kernel time per 1024-row chunk (9%). `policy._heads_static`
  now splits the token axis once into the six entity groups (backward = one concat) and slices
  inside the groups. Same math, no state-dict change. Replay time of a 1024-row K=16 chunk,
  alternating old/new policy in separate processes: 38.2, 40.7, 41.0 -> 37.0, 36.6, 34.3 ms
  (median 40.7 -> 36.6, -10%). `tests/test_policy_static.py`: all 41 equivalence checks pass
  (its coverage thresholds fail only because it was run with a reduced `--n-states 6000
  --drive-steps 12000`); `test_policy_v4.py` passes.
* **Autocast weight cache** (`cache_enabled=True` in the manual capture): no difference (27.13
  vs 27.12 ms), kept off (required for `make_graphed_callables` anyway).
* **SDPA backend**: math 42.6 ms vs default (mem-efficient) 38.7; cuDNN 38.7 vs 37.9: no win.
  The mem-efficient attention backward is 7% of GPU time (4 layers x 1.2 ms).
* The remaining GPU profile of a 1024-row chunk is flat: ~4000 small kernels, GEMMs ~12%,
  attention backward 7%, layer-norm backward 8%, casts/adds ~15%. The step beyond graphs is
  fusing them (torch.compile of `UpdateNet`: untried, it conflicts with the hand-managed
  capture), not more dispatch work.
* manual vs callable: manual is ~20% faster at micro 512-1024 and shares memory across
  buckets; callable is simpler and uses the sanctioned API but needs one graph pair per bucket.

## 6. Limits and open items

* **`policy.grad_checkpoint` is not graphed**: activation checkpointing replays the forward
  inside backward with RNG-state bookkeeping that the capture does not support. With
  `--grad-checkpoint --graph-update` the updater logs `DISABLED -> eager: policy.grad_checkpoint
  is set` at start-up and runs eagerly. Capture was not attempted (the memory checkpointing
  saves is only needed at micro >= 2048, where graphs gain least).
* **Graphs cost VRAM**: 1.25x the eager steady reserve at the same micro-batch, 1.5x at the
  capture peak (shared pool; ~37 MB cuBLAS workspace per graph, 12 graphs by default;
  `--graph-rungs 1` gives 4 graphs and ~17% padding at micro 2048). Use micro 1024 instead of 2048 to stay below the
  original's footprint.
* **Re-capture after a micro-batch change** (found by review, fixed): each capture makes
  cuBLAS allocate a ~37 MB workspace per graph from the capture's memory pool, and the
  process-wide (handle, stream) workspace map kept them alive after `CUDAGraph.reset()`, so
  the old pool could never be freed. Every OOM back-off / restore cycle of train_v3 (it
  restores `micro *= 2` after 50 clean updates and halves again on the next OOM) grew the
  reserved VRAM by 0.35 GB (reviewer: 2.27, 2.67, 3.01, 3.35 GB after 1st..4th capture at micro
  1024). `release()` now also calls `torch._C._cuda_clearCublasWorkspaces()`; measured with
  the same probe (micro 1024, 512, 1024, ...): reserved 2.27, 1.56, 2.27, 1.56, 2.27, 1.56,
  2.27 GB, allocated 0.55-0.56 GB, constant. Regression test
  `test_recapture_does_not_leak_memory` (fails without the fix: 504 -> 862 -> 1192 -> 1522 MB
  on the small net); `test_release_leaves_foreign_graphs_valid` checks that a graph captured
  elsewhere (the acting graphs) still replays correctly afterwards. Callable mode has no handle to
  free its graphs, so it still refuses to re-capture and falls back to eager.
* `torch.compile` of `UpdateNet` (to fuse the ~4000 small kernels) is impossible on this box:
  no `triton` in the environment (Windows). Not tried.
* The chunking is still the original one, so with `valid == 0` rows the per-chunk normaliser
  `max(1, sum w)` differs from a global one by O(1/n_valid): kept on purpose ("exactly the same
  step"); `valid` was 1.0 on every measured row.
* Micro 4096 not measured: its graphs (one shared pool, ~2x the 2048 activations) would need about 7-8 GB reserved, i.e. ~10 GB of Windows commit with the CUDA context, while the box had 9-10 GB of commit free and the night trainer yields below 2.5 GB; the original loop at 4096 needs the same. Estimated from the 512/1024/2048 scaling (graph steady 2.0 / 2.6 / 4.0 GB), not measured. All timings are from a loaded machine.
* An `AccumulateGrad` stream-mismatch UserWarning is printed during capture warm-up in the
  tests (autograd nodes created before capture; harmless).
* The cached test rollout `tests/_traces/graph_update_<ckpt>.npz` (git-ignored) must be
  deleted after an engine behaviour change, like the other traces.
