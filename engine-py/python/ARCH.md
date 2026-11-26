# BalatroPolicy v2 — entity-token transformer (policy.py)

Implements docs/research/03-rl-design.md §7 over the factored obs/mask dicts
from `balatro_env` (docs/ENV_SPEC.md). Used by train_v2.py (PPO) and intended
for reuse by the MCTS build (clean `act`/`evaluate` split, composite
log-probs, value head; `clone_state`/`restore_state` on the env side).

## Tokens (45 total, d_model = 192)

| slots | area | features -> token |
|---|---|---|
| 0–15 | hand | `card_proj(F_CARD=26)` + embeddings of enhancement(16d)/edition(12d)/seal(12d) via `card_aux_proj` |
| 16–25 | jokers | `joker_proj(F_JOKER=16)` + catalog-id embedding + edition embedding. Trigger order = slot order (J_POS feature + positional embedding) |
| 26–29 | consumables | `cons_proj(3)` + catalog-id embedding |
| 30–38 | shop | `shop_proj(8)` + catalog-id embedding + edition embedding (rows: 6 cards, voucher, 2 packs) |
| 39–43 | pack choices | shared `card_proj` + card aux embeddings + catalog-id embedding |
| 44 | global | MLP(g_in -> 384 -> 192) over global(359, incl. 45-bit unlock mask + unlock_fraction) ⊕ deck_remaining(52) ⊕ deck_aux(19) ⊕ boss/blind embeddings(32+32) ⊕ voucher emb(16) ⊕ open-pack catalog emb(192) |

- One shared catalog-id embedding table (276+1, 192), padding_idx 0.
  Catalog ids index `be.catalog_keys()` DIRECTLY (list includes "" at 0).
- Learned positional embedding over all 45 slots (gives joker trigger order
  and shop-row identity), + LayerNorm.
- Absent entities (present flag 0) are key-padding-masked out of attention.

## Encoder

`nn.TransformerEncoder`: 4 layers, d=192, 6 heads, FF 768, GELU, pre-norm,
dropout 0. Output LayerNorm. Attention-pooling (learned query over present
tokens) ⊕ global-token output -> trunk MLP (384 -> 1024 -> 1024, GELU).

**4,533,364 parameters** at default config (d_model/n_layers/d_ff/d_trunk
CLI-configurable in train_v2.py).

## Heads (composite log-prob = sum of chosen components)

1. **action-type** (17-way, masked; 19-way with `obs_r5`, env revision 5: 17 = `reroll_boss`, no arguments;
   18 = `reach`, two window-space slots chosen by the hand-target head): `action_type_mask` ∧ modelled types. `move_joker` (7) IS modelled (the env masks it under
   `auto_order`); only the reserved `rearrange_hand` (16) is not. play/discard additionally gated on
   their subset head being non-empty.
2. **play/discard subset** (637 static ≤5-of-10 subsets over the hand WINDOW =
   hand slots 0–9; the original 218 ≤5-of-8 rows come first and unchanged, then
   the 163 rows containing slot 8 and the 256 containing slot 9; engine sorts
   hand desc, so the window holds the 10 highest cards — hands >10 keep the tail
   visible but unreachable below env revision 5 (revision 5: the `reach` action brings any held card in); Cerulean Bell's forced card is
   always brought inside the window by the env, engine-py/README.md "The hand
   window"). Score: per-card embedding (192→64) summed over the subset
   via the (637,10) matrix + trunk-context bias -> shared MLP -> separate
   play/discard scalar outputs. Masked exactly like v1 (card_mask, forced
   cards, select_bounds).
3. **pointer heads** (trunk query · token keys, d_k=64, per-head
   projections): sell_joker(10), sell_consumable(4), use_consumable(4),
   buy(9 incl. voucher row 6), buy_and_use(6), open_pack(2 = shop rows 7–8),
   pick_pack(5). Masked by the corresponding env masks.
4. **hand-target head** (autoregressive pointer, ≤3 steps): for
   use_consumable (bounds from `use_target_bounds`) and pick_pack_card
   (bounds from a Python-side table mirroring engine highlight_limits,
   capped by hand size — the env doesn't export pack-pick target bounds).
   Query = trunk ctx + source-token (chosen consumable/pack card) + count
   embedding; keys = 16 hand tokens + learned STOP key. Per step: mask
   already-picked / absent cards; STOP legal iff count ≥ lo; for **Aura**
   only edition-free, face-up cards; **Death** is an ordered pair (click
   order preserved; all other target sets sent sorted ascending, the
   engine-canonical order). Sequence log-prob/entropy summed; a STOP sample
   only exists when the sequence ended before hi.
5. **value** from the trunk.

Fallback rows (`valid=0`): if no modelled type is legal (theoretical corner:
forced Cerulean-Bell card in slot ≥8), sampling forces END_SHOP internally,
the trainer executes `env.legal_actions(i)[0]` instead and the row is
excluded from the policy loss. Observed 0 times in local smokes.

Masking uses -1e9 (not -inf) so masked probabilities are exactly 0 without
NaNs; logits/logp are computed in fp32 even under bf16 autocast.

## Verification (scratchpad tests, 2026-07-17)

- `evaluate()` reproduces `act()`'s composite logp exactly (max diff 0.0)
  over 6,400 random-policy vec steps; 0 IllegalActionError.
- Directed target test: 6,810 forced targeted actions across 454 states all
  present in `env.legal_actions()` (385 Death ordered pairs, 9 Aura, 4,418
  multi-target). This test caught a real off-by-one (catalog ids index
  `catalog_keys()` directly; ids are NOT list-index+1).

## Static / sync-free forward (2026-11, local R&D)

`forward`/`act`/`evaluate` are now static-shape and sync-free (no `.item()`,
`nonzero`, boolean-index assignment or tensor-valued Python branching): every
head is computed densely for all rows and the taken branch is picked with
`where`/`gather` by `a_type`; the hand-target head is a fixed MAX_TGT-step scan;
move-joker's two steps are dense. Same factorization, masks, entropy
definition and parameters (state_dict unchanged). `forward_legacy` /
`act_legacy` / `evaluate_legacy` keep the old data-dependent implementation as
the test oracle. Heads (logits, log_softmax, value) always run in fp32 under
autocast. Sampling is Gumbel-max (graph-safe). `act()` additionally returns the
packed `ipack` (B, IP_COLS int64) / `fpack` (B,3) for ONE device->host copy.

- `StaticBatch` (one pinned staging buffer + one H2D copy) and `GraphActor`
  (CUDA-graph replay of `act_packed`, one graph per token bucket K) are the
  rollout fast path. `k_tokens=K` runs the transformer on only the first K
  present tokens (a row has ~7 of 45 present on average): exact whenever every
  row has `n_tok <= K` (`token_counts_np`/`pick_k` on the host batch). A row
  with `n_tok > K` is silently wrong; `check_k_tokens(out, K)` (syncs; debug
  only) raises on that. Measured occupancy over 51k driven env steps of the
  stakemix3 checkpoint at stake 8/3: p99 = 19, p99.9 = 23, max 24 tokens, so
  K=24 covers all observed rows (K=16 would overflow 1.4% of rows; batch-level
  bucket selection in `GraphActor` handles that).
- Trainer integration (not done; for the trainer rewrite): wire `GraphActor` +
  `StaticBatch`, store `n_tok` in rollout storage and use `k_tokens=pick_k(max
  n_tok of the minibatch)` in the update. `--compile` in train_v2.py is a no-op
  (the loop calls act()/evaluate() on the wrapper, which compile does not
  intercept, and a compiled wrapper saves `_orig_mod.`-prefixed keys); nothing
  in the static path depends on it.
- `grad_checkpoint=True` recomputes each encoder block in backward (~-64%
  activation memory, ~+12% update time).
- GOTCHA: `nn.TransformerEncoder` in eval()+no_grad takes PyTorch's fused fast
  path, which uses tanh-approximate GELU, i.e. a slightly different function
  (max activation diff ~1e-2) from the train-mode path the net was trained
  with. The static encoder reproduces the train-mode (exact erf GELU) math.
- Tests: `python/tests/test_policy_static.py` (needs a GLOBAL_LEN-359
  checkpoint); benchmarks: `python/bench_policy.py`.

## Env revision 5 branches (`obs_r5=True`)

Additive and zero-initialised like the v4 branches (see engine-py/README.md "Env revision 5"): `r5_glob`
(MLP over `g_r5`) into the global token, `r5_shop_card` / `r5_shop_aux` (the identity of a playing card on
offer, from `tok_r5`) into the shop tokens, the extra modified-card rows of `tok_r5` into the deck pool (same
shared card encoder), and two zero rows in the type head. `policy.load_r4_checkpoint` loads a revision-4
checkpoint; nets built without `obs_r5` keep the 17-wide head. Aura may target a face-down card in an `obs_r5` net.

**Reach and capacity** (engine-py/README.md "Env revision 5: reach and capacity"): an `obs_r5` net has the token
layout `hand(32) | jokers(24) | consumables(16) | shop(15) | pack(5) | global(1)` (93 slots, `policy.Layout`),
built from the env's base arrays and `x5` rows by `_merge_r5`; groups stay contiguous in the old order, `pos_emb`
has 93 rows (a 45-slot checkpoint is widened by `adapt_state_dict`), the pointer heads have windows up to 24 wide,
the hand-target head's STOP index is 32. The reach action is two picks on the hand-target head (`_tgt_scan(reach=...)`):
step 0 over the held cards outside the 10-slot window, step 1 over the unforced window cards; `r5_reach` is its
query context. Token buckets are `policy.k_buckets` (`(16, 24, 32, 45, 64, 93)`); use `pick_k(n, policy.k_buckets)`.
