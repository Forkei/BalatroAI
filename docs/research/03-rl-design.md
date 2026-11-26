# RL for Balatro-like Roguelike Deckbuilders — Research Report

*Research agent report, 2026-07-16.*

## 1. Prior work on deckbuilder / card-roguelike RL

### 1.1 Balatro specifically

**taggarttufte/balatro-rl** — the most informative prior attempt ([github.com/taggarttufte/balatro-rl](https://github.com/taggarttufte/balatro-rl)). PPO agent, 8 architecture versions over ~5 months, concluded April 2026. Key data points:

- **Peak result: 2.35% win rate** (vs. ~70% for skilled humans, <0.01% random).
- V1–V3 trained against the live game via a Lua mod + IPC at **~14 steps/sec**; pivoting to a pure-Python simulator gave **~1,000-1,500 sps (~12,500x faster wall-clock training)** — described as the single most important decision.
- Best architecture (V7): 434-dim observation → embedding → 4 residual blocks → **hierarchical action head: intent Categorical(3: play/discard/use-consumable) + a learned card-subset head over the 218 possible ≤5-of-8 combinations**, plus Discrete(17) for blind/shop actions.
- Heavy reward shaping got it from ~0% to 2.35%, but **six reward-tuning runs stayed trapped in a 2.0–2.35% band**; the policy fixated on one joker combo regardless of reward restructuring.
- **Scaling the network 5.5x (13.6M params) made things worse** (0.16%); self-play (V8) collapsed. Retrospective conclusion: "shaped-reward PPO cannot discover the multi-step coordinated strategies Balatro requires" — the bottleneck is **search capacity, not network size**; recommended next step: **MCTS + neural priors**.
- Fixed seeds inflated results via memorization (V4); a full audit of joker implementations in the sim was a prerequisite for trustworthy numbers.

**BalatRobot** ([balatrobot.com](https://balatrobot.com/)) — the strongest known Balatro bot is **not end-to-end RL**: deterministic solver for hand-play, Thompson-sampling contextual bandit for shop decisions, expected-value heuristics for packs, joker scoring as a 0–100 blend of learned value + hand-crafted features. Reached **ante 39 with a float-overflow score**. Evidence that decomposing the game and using search/solvers massively outperforms naive end-to-end policy gradients.

Other infrastructure: [coder/balatrobot](https://github.com/coder/balatrobot), [cassiusfive/balatro-gym](https://github.com/cassiusfive/balatro-gym), [evanofslack/balatro-rs](https://github.com/evanofslack/balatro-rs) (**Rust "Balatro-lite" engine with exhaustive `gen_moves()` and PyO3 bindings** — missing spectrals, boss modifiers, enhancements), [CzJLee/Balatro-AI](https://github.com/CzJLee/Balatro-AI).

### 1.2 Slay the Spire
Recent published StS work is mostly LLM-agent based ([Language-Driven Play, FDG 2024](https://dl.acm.org/doi/fullHtml/10.1145/3649921.3650013); structured-memory LLM agents reaching Ascension 6–8 in StS2). Community RL ([zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent)) follows the same recipe recommended here — **headless simulator for training, bridge mod for the real game**. The strongest StS bots historically use search over a hand-written simulator; no published end-to-end RL agent beats good humans across full runs.

### 1.3 Hearthstone / LOCM / Dominion / MTG
- **Hearthstone**: Kachalsky et al. ([IEEE 2018](https://ieeexplore.ieee.org/document/8260800/)) split the action space + tree-walking. [DTCard (2026)](https://doi.org/10.3390/app16073117): Decision Transformers for card games.
- **ByteRL** won Legends of Code and Magic as the only end-to-end RL entry (PPO-family + optimistic smooth fictitious play), though exploitable ([arXiv 2404.16689](https://arxiv.org/abs/2404.16689)).
- **Dominion** — most architecturally relevant: Gerigk & Engels ([AIIDE 2023](https://ojs.aaai.org/index.php/AIIDE/article/view/27518)) used a **multiset (DeepSets-style) representation and SAC adapted to variable-size action sets** — competitive with search-based agents, no heuristics.
- **MTG**: no strong full-game agent — beyond current methods.

**Cross-cutting lesson:** every success in this genre either (a) restricts/decomposes the decision space, (b) uses search over a simulator, or (c) uses set-based permutation-invariant encoders + variable-action-set algorithms. Pure flat-action PPO on the full game has never produced a strong deckbuilder agent.

## 2. Action-space design for compositional actions

- **Invalid action masking is table stakes**: Huang & Ontañón ([FLAIRS 2022](https://costa.sh/blog-a-closer-look-at-invalid-action-masking-in-policy-gradient-algorithms.html)) — masking logits before softmax yields valid policy gradients; used by AlphaStar and OpenAI Five.
- **Autoregressive heads + pointer networks** (AlphaStar): action-type head first, then arguments sequentially, each conditioned on previous parts; pointer networks attend over variable-size entity sets ([Nature paper](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf)). Canonical pattern for "select a variable-size subset of variable entities."
- **Action representation / candidate generation**: learning action embeddings and evaluating a subset of feasible actions (Axie Infinity, [arXiv 2206.12700](https://arxiv.org/abs/2206.12700)).
- **Key Balatro arithmetic**: "choose 1–5 of 8 cards" is only **C(8,1)+…+C(8,5) = 218 combinations** — small enough for a flat masked categorical. Play/discard does **not** need pointer networks; shop/consumable targeting benefits from pointer-style heads.
- **Factored/hierarchical spaces**: decision-type head → per-type argument heads keeps each head small and maskable; the Dominion work shows scoring each available action's embedding is a clean alternative for shop purchases.

## 3. Network architectures for set/sequence inputs

- **Transformer over entity tokens** is the proven default. Cards/jokers/shop items as tokens with type embeddings; attention models joker-joker and joker-hand synergies — exactly Balatro's structure.
- **DeepSets** sufficient for order-insensitive collections, but Balatro joker order matters (left-to-right trigger order) → jokers need **positional encoding**.
- **Item-identity embeddings**: 150 jokers + consumables + editions/seals — learned embedding table for identity **concatenated with metadata features** (rarity, cost, sell value, effect-class, trigger-condition class, current scaling counter values). Scaling counters must be in the token.
- Pointer-network output heads reuse the same token embeddings for selection (AlphaStar pattern).

## 4. Algorithm choice

- **PPO + masking**: cheapest, best-supported; but evidence says it plateaus (~2% win rate). Good baseline and env-debugging tool.
- **Stochastic MuZero** ([ICLR 2022](https://openreview.net/forum?id=X6D9bAHhBQ1)): strongest published match for this problem class — MCTS with **afterstates and chance nodes**, SOTA on 2048, GM-level backgammon with small search budgets.
- **Given a perfect fast simulator, no learned model needed**: **AlphaZero-style MCTS on the real simulator** with chance nodes / sampled determinizations of future draws (search must sample future RNG, not exploit realized RNG). Gumbel MuZero/AlphaZero variants cut simulation budgets ([LightZero](https://arxiv.org/pdf/2310.08348)). Balatro fits afterstates perfectly: play/discard → deterministic scoring → stochastic refill.
- **Offline RL / Decision Transformers**: no good-play corpus exists. Skip.
- **Search-hybrid decomposition** (BalatRobot): exact/greedy hand solvers + learned strategic layer is the current practical SOTA and a strong fallback.

## 5. Reward design

- **Sparse win/loss is hopeless** at horizon ~hundreds of decisions from a <0.01% random win rate. But shaping on *strategy guesses* (synergy bonuses) created inescapable local optima. Shape on **objective progress** only.
- Recommended: per-blind terminal reward = f(ante, cleared?); on failure, fraction of required chips scored (log-scaled, monotone in true objective); final reward dominated by ante reached / win.
- **Curriculum**: (a) **reverse ante curriculum** — start episodes at later antes with plausible sampled loadouts, shrink toward ante 1 ([Florensa et al. 2017](https://www.ri.cmu.edu/app/uploads/2017/11/florensa17a.pdf), [RFCL ICLR 2024](https://reverseforward-cl.github.io/)); a perfect simulator makes state resets trivial; (b) stake/deck curriculum.
- **Seeds: train on random seeds** (fixed seeds → memorization). Fixed seed *sets* for evaluation only.

## 6. Throughput references

| Stack | Reported throughput |
|---|---|
| Live Balatro via Lua mod | ~14 sps (balatro-rl) |
| Pure-Python Balatro sim | ~1,000-1,500 sps/env (balatro-rl) |
| Sample Factory (async PPO, C++ envs) | 100–130k FPS ([arXiv 2006.11751](https://arxiv.org/pdf/2006.11751)) |
| EnvPool (C++ env pool) | 1M FPS Atari on 256-core DGX ([arXiv 2206.10558](https://arxiv.org/abs/2206.10558)) |
| PufferLib 2.0/3.0 | 300k–1.2M SPS training on one GPU; 3–5M SPS in 3.0; C envs 100M+ sps ([RLC 2025](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf)) |
| JAX-native envs (pgx, gymnax) | 10–100x Python; Generals.io JAX 50.7M sps on one H200 |

**Assessment**: JAX-native has the highest ceiling but Balatro's rule engine (150 heterogeneous branchy jokers, dynamic deck, shop state machine) is a poor fit for `vmap`, and correctness auditing is harder. **A Rust core with PyO3 bindings under PufferLib-style vectorized workers is the sweet spot**: ~1–10 µs/step vs ~1 ms Python → 0.1–1M+ env-sps aggregate on a single GPU box, saturating a single-GPU PPO learner. For MCTS, Rust is also right: tree search wants fast sequential `step()`/`clone()`, which JAX handles poorly.

---

## 7. Recommendations

### Observation encoding
**Entity tokens, transformer encoder (4–6 layers, d≈128–256):**
- Hand cards (≤8–10 tokens): rank, suit, enhancement, edition, seal, debuffed flag.
- Jokers (≤5–10 tokens, **positional encoding** for trigger order): identity embedding ⊕ metadata (rarity, cost, sell value, effect-class one-hots, scaling counter values, eternal/perishable/rental flags).
- Consumables, shop slots, active vouchers: same token scheme with type embeddings.
- **Deck-remaining summary**: 52-dim count vector (+ enhancement counts) — makes future draws a known distribution; essential for draw-odds play.
- Global scalars: ante, blind type + boss-effect embedding, chips required/scored, hands/discards left, money, hand levels, round/tags.
- Pool (attention pooling or CLS) ⊕ scalars → policy/value trunk.

### Action-space factorization
1. **Decision-type head** (masked categorical): play / discard / use-consumable / sell-joker / buy-slot-i / reroll / pack-choice / skip-blind / select-blind / end-shop / reorder.
2. **Card-subset head** for play/discard: flat masked categorical over 218 subsets (score each subset by summing selected-card embeddings through a small MLP). Fall back to autoregressive pointer if hand size >10.
3. **Pointer heads** (attend over entity tokens, masked) for: sell target, consumable target(s), pack pick, buy target. Autoregressively conditioned on decision type.
4. Joker **reorder** as "move i to j" pointer pair (deferrable / heuristic initially).

### Algorithm — staged
- **Phase 1 (baseline + env validation): PPO with invalid-action masking**, PufferLib vectorization, random seeds, ante-progress reward, reverse-ante curriculum. Target: beat the 2.35% benchmark quickly; stress-tests simulator correctness.
- **Phase 2 (main bet): Gumbel-AlphaZero-style MCTS on the real simulator + chance nodes** — afterstates after each action; chance nodes sample draws from the known remaining deck; hide realized future RNG via per-simulation determinization. LightZero or custom Rust tree.
- **Fallback A**: hybrid decomposition — exact/beam hand-play solver (218 subsets enumerable) + RL only for shop/economy/skip. What the strongest existing bot does.
- **Fallback B**: distill MCTS visit counts into the PPO policy (AlphaZero-style) for cheap deployment.

### Reward & curriculum
Terminal +R_win; per blind cleared small bonus increasing with ante; on loss chips_scored/chips_required (log-scaled). **No synergy shaping.** Eval: win rate + mean ante on held-out random seeds.

### Training stack
- **Env: Rust crate** (full fidelity, property-tested against the real game via balatrobot) + **PyO3 bindings**.
- **Trainer: PufferLib (PPO phase)**; LightZero or custom Rust MCTS workers + PyTorch learner (search phase). Single-GPU box target: ≥100k env-sps PPO; ≥1k full-tree moves/sec MCTS self-play.
- Sim must expose: full state, legal-move enumeration, cheap `clone()`, seeded-RNG injection for chance-node sampling.

Key sources: [balatro-rl](https://github.com/taggarttufte/balatro-rl) · [balatrobot.com](https://balatrobot.com/) · [balatro-rs](https://github.com/evanofslack/balatro-rs) · [Stochastic MuZero](https://openreview.net/forum?id=X6D9bAHhBQ1) · [Huang & Ontañón masking](https://costa.sh/blog-a-closer-look-at-invalid-action-masking-in-policy-gradient-algorithms.html) · [AlphaStar](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/) · [Dominion AIIDE 2023](https://ojs.aaai.org/index.php/AIIDE/article/view/27518) · [Axie action representation](https://arxiv.org/abs/2206.12700) · [LightZero](https://arxiv.org/pdf/2310.08348) · [Reverse curriculum](https://www.ri.cmu.edu/app/uploads/2017/11/florensa17a.pdf) · [PufferLib](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf) · [EnvPool](https://arxiv.org/abs/2206.10558) · [pgx](https://github.com/sotetsuk/pgx)
