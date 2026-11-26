"""Evaluation harness for BalatroAI policies (packed array API, static policy path).

Rules baked in (the development log 1.2, docs/V4_DESIGN.md D1):
  * greedy evals of nets with a move_joker head fall into argmax 2-cycles; every
    eval therefore runs with a loop guard (`guard_moves`: mask move_joker after
    that many consecutive joker moves in an env) unless the env does it natively
    (obs_version 4 `move_budget`), and
  * truncations (step cap) are counted and reported separately, never silently
    as losses;
  * one row per seed is returned/written so variants are compared PAIRED on
    identical seeds.

CLI:
  python evalkit.py --ckpt X.pt --panel SOLVE --n 1000 --stake 1 --out rows.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
from policy import (  # noqa: E402
    BalatroPolicy, C_PRESENT, FP_VALUE, IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT,
    K_BUCKETS, needy_count_np, pick_ext, pick_k, token_counts_np,
)

A_PLAY, A_DISCARD, A_MOVE_J, A_BUY, A_PICK = 2, 3, 7, 8, 12
_MB = P.PACKED["mask_b"]
_OI = P.PACKED["obs_i"]
_OF = P.PACKED["obs_f"]
STICKER_COLS = {"eternal": 0, "perishable": 1, "rental": 2}   # spec.rs SX_*
_TYPE_OFF = _MB["action_type_mask"]["offset"]
_GID_OFF = _OI["global_ids"]["offset"]        # [boss, blind, voucher, pack]
_JID = _OI["jokers_id"]                       # catalog id of every owned joker slot
_JSELL = _MB["joker_mask"]                    # sell_joker legality per slot
A_SELL_J = 4
BLIND_KEYS = list(be.blind_keys())            # catalog::blind_id is 1-based
ACTION_NAMES = list(be.env_spec()["ACTION_TYPES"])
N_ACTION_TYPES = max(len(ACTION_NAMES), 17)   # 18 from env revision 5 (reroll_boss), 17 before

# Build goals (docs/BUILD_GOALS.md): names by goal code (0 = none, k = HAND_TYPES[k - 1]).
BUILD_NAMES = list(be.env_spec().get("BUILD_GOALS") or ["none"])
BUILD_KEYS = ("build_goal", "build_goal_mix", "build_goal_switch")
# `--build-goal auto` chooses among these unless --build-candidates says otherwise
AUTO_CANDIDATES = ("none", "pair", "two_pair", "three_of_a_kind", "straight", "flush", "full_house",
                   "four_of_a_kind", "high_card")

PANELS = {
    # continuity reference used since July 2026 (PHASE0_BASELINE.md)
    "SOLVE": lambda i: f"SOLVE{i:04d}",
    # disjoint panels for the local R&D phase
    "DEV": lambda i: f"DEV{i:05d}",   # in-training eval, checkpoint selection
    "TST": lambda i: f"TST{i:05d}",   # probe endpoints / decisions
    "FIN": lambda i: f"FIN{i:05d}",   # milestone headlines only
}


def panel_seeds(panel: str, n: int, first: int = 0) -> list[str]:
    return [PANELS[panel](i) for i in range(first, first + n)]


def load_policy(ckpt_path: str, device, obs_version: int | None = None,
                build_goals: bool = False, type_skip: bool = False) -> BalatroPolicy:
    """Build a BalatroPolicy with dims inferred from the weights and load it.
    `obs_version` 5 builds the env-revision-5 net (obs_r5) even for a revision-4
    checkpoint, which is loaded with zero-initialised additions
    (`policy.load_r4_checkpoint`); None keeps the net the checkpoint was trained as.
    `type_skip=True` adds the zero-initialised type skip connection (docs/TYPE_SKIP.md) to a net
    without it; a checkpoint with `type_skip.*` weights always gets it."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    cfg = (ck.get("config") or {}) if isinstance(ck, dict) else {}
    d_model = sd["out_norm.bias"].shape[0]
    arch = dict(
        d_model=d_model,
        d_ff=sd["encoder.layers.0.linear1.weight"].shape[0],
        d_trunk=sd["trunk.0.weight"].shape[0],
        n_layers=len([k for k in sd if k.endswith(".self_attn.in_proj_weight")]),
        n_heads=cfg.get("n_heads") or (8 if d_model % 6 else 6),
    )
    arch["obs_v4"] = any(k.startswith("v4_") for k in sd)   # obs-v4 net: needs obs_version 4
    arch["obs_r5"] = any(k.startswith("r5_") for k in sd) or obs_version == 5   # needs obs_version 5
    if arch["obs_r5"]:
        arch["obs_v4"] = True
    if "DESC_CAT" in sd:                                    # descriptor branch: tables ride in the checkpoint
        arch["desc"] = {"catalog": sd["DESC_CAT"], "blind": sd["DESC_BLIND"]}
    # build goals: a net trained with them has the build branch (docs/BUILD_GOALS.md); `build_goals=True`
    # adds the zero-initialised branch to any other net (it then computes the checkpoint's function)
    arch["build_goals"] = any(k.startswith("build_") for k in sd) or build_goals
    has_ts = any(k.startswith("type_skip.") for k in sd)
    if has_ts or type_skip:
        arch["type_skip"] = True
    pol = BalatroPolicy(**arch).to(device)
    if pol.obs_r5:
        from policy import load_r4_checkpoint
        load_r4_checkpoint(pol, sd)
    elif ((pol.build_goals and not any(k.startswith("build_") for k in sd))
          or (pol.has_type_skip and not has_ts)):
        missing, unexpected = pol.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(("build_", "type_skip.")) for k in missing), (missing, unexpected)
    else:
        pol.load_state_dict(sd)
    return pol


def set_play_prior(pol: BalatroPolicy, value: float) -> float:
    """Set the play head's score-preview weight (`pv_play_skip.weight[0, PP_DELTA_BEST]`, what
    `--pv-prior` initialises) to `value`; returns the previous value."""
    from policy import PP_DELTA_BEST
    if not hasattr(pol, "pv_play_skip"):
        raise SystemExit("the play preview weight exists only in obs-v4 / revision-5 nets")
    with torch.no_grad():
        old = float(pol.pv_play_skip.weight[0, PP_DELTA_BEST])
        pol.pv_play_skip.weight[0, PP_DELTA_BEST] = value
    return old


def refuse_stickered_offers(arrays: dict, stickers, min_jokers: int = 0) -> None:
    """Eval-time rule on an obs-v4 env: never take an offer (shop row or pack
    card) that carries one of ``stickers`` once ``min_jokers`` jokers are owned.
    Uses only what the observation shows (``shop_x`` / ``pack_x`` / ``jokers``);
    edits the host mask buffer in place."""
    mb, of = arrays["mask_b"], arrays["obs_f"]
    n = mb.shape[0]
    jf = _OF["jokers"]
    owned = (of[:, jf["offset"]:jf["offset"] + jf["len"]].reshape(n, *jf["shape"])[:, :, 0] > 0.5).sum(1)
    late = owned >= min_jokers
    for xname, mname, a_type in (("shop_x", "shop_mask", A_BUY), ("pack_x", "pack_mask", A_PICK)):
        xf, mf = _OF[xname], _MB[mname]
        x = of[:, xf["offset"]:xf["offset"] + xf["len"]].reshape(n, *xf["shape"])
        m = mb[:, mf["offset"]:mf["offset"] + mf["len"]]
        bad = np.zeros(m.shape, dtype=bool)
        for st in stickers:
            bad |= x[:, :, STICKER_COLS[st]] > 0.5
        m[bad & late[:, None]] = 0
        mb[:, _TYPE_OFF + a_type] &= m.any(1).astype(mb.dtype)


@torch.no_grad()
def run_panel(policy, seeds, *, device, stake: int = 1, unlock: str = "random",
              deck: str | None = None, greedy: bool = True, guard_moves: int = 2,
              amp_dtype=torch.bfloat16, threads: int = 6, chunk: int = 512,
              step_cap: int = 4000, env_extra: dict | None = None,
              refuse_stickers: tuple = (), refuse_min_jokers: int = 0,
              stats_out: dict | None = None, track_joker_id: int = 0,
              protect_joker_id: int = 0, shop_strategy=None, build_goal: str | None = None,
              build_candidates: tuple = AUTO_CANDIDATES, trace=None) -> tuple[list[dict], dict]:
    """Play each seed once. Returns (rows, stats).

    rows: one dict per seed: seed, won, final_ante, blinds, steps, moves,
          truncated, last_blind (key of the blind being played when it ended).
          `won` means "the episode's goal was reached" (the boss of the goal
          ante fell): at the default goal 8 that is the plain win, bit for bit
          the old column. With a goal key in the env config (`goal_ante`,
          `goal_ante_mix`) every row also carries `goal`, the episode's goal
          ante (appended last; default-goal CSVs keep their old columns).
    stats: action histogram, steps/s, decisions with hand > 8.
    stats_out: optional dict; when given and the env config has a tactician, it
          receives `tactics_stats` (flat counters summed over chunks, layout
          `core::TS_*`, see docs/TACTICS.md).
    track_joker_id: catalog id of a joker (a start-kit joker): every row gets
          `kit_gone_step` (number of actions taken when the joker was first no
          longer owned, -1 = never) and `kit_held_b1` (still owned when the first
          blind was cleared: 1 / 0, -1 = no blind cleared).
    protect_joker_id: eval-time rule, the joker with this catalog id can never be
          sold (its `joker_mask` slots and, when nothing else is sellable, the
          sell_joker action type are masked): the audit's "kept" variant.
    shop_strategy: a `shop_strategies.ShopStrategy` (docs/SHOP_STRATEGY_PROBE.md):
          at every shop-state decision it may veto the net's choice (the net then
          re-picks among the allowed actions) or replace it by a legal action of
          its own; everywhere else the net decides. Rows gain its per-game firing
          counts and build fingerprint. With the strategy "none" every action and
          every row field of the plain path is unchanged.
    build_goal: (docs/BUILD_GOALS.md) a goal name plays every run under that hand-type goal
          (enforced by the env's play mask); "auto": at the first Blind Select of every ante
          (ante 1 included) the value head is evaluated on that state under each of
          `build_candidates` and the run continues under the goal with the highest value (ties:
          the first candidate). Rows gain `build`, `build_end`, `build_seq` (auto: "ante:goal"
          per decision), `plays`, `build_plays` (plays of the goal active at that play),
          `top_type` / `top_share` (the most played hand type); `stats["type_plays"]` sums the
          plays per hand type. The same columns appear with a build key in `env_extra`.
          None (default): rows and actions as without the feature.
    trace: an object with `pre(vec, arrays, a_type, ip, active, seeds, steps)` (called with the decision
          about to be stepped, after the guard) and `post(arrays, active)` (after the step), for action
          traces (`challenge_panel.Tracer`). Read-only; None (default) = nothing is called.
    """
    cfg = {"unlock_mode": unlock, "stake": stake}
    if deck:
        cfg["deck"] = deck
    if env_extra:
        cfg.update(env_extra)
    if cfg.get("wall_starts"):
        raise ValueError("wall_starts is a training-only env key: an evaluation plays real starts only")
    auto = build_goal == "auto"
    if build_goal:
        if any(cfg.get(k) is not None for k in BUILD_KEYS):
            raise ValueError("build_goal given twice: as an argument and in env_extra")
        if not auto and build_goal not in BUILD_NAMES:
            raise ValueError(f"unknown build goal {build_goal!r} (known: {BUILD_NAMES} or 'auto')")
        cfg["build_goal"] = "none" if auto else build_goal
    cand_codes = [BUILD_NAMES.index(c) for c in build_candidates] if auto else []
    # per-type play counters: the build keys, or `reward_type_play` (--count-types: all-zero bonuses count the
    # plays per scored hand type and change nothing else; a rejected play counts, as with the build keys)
    with_build = any(cfg.get(k) is not None for k in BUILD_KEYS) or bool(cfg.get("reward_type_play"))
    type_tot = np.zeros(len(BUILD_NAMES) - 1, dtype=np.int64)
    if getattr(policy, "obs_r5", False) and int(cfg.get("obs_version", 3)) < 5:
        # an env-revision-5 net (obs_r5) plays env revision 5: the callers that hard-code
        # obs_version 4 for their v4 nets (kit_panel, tactics_eval, autopsy) keep working
        cfg["obs_version"] = 5
    rows: list[dict] = []
    # The `goal` column appears only when some episode can have a goal other than 8: a mix, or an
    # explicit goal_ante != 8. An explicit {"goal_ante": 8} is the old env, so its CSV keeps the old columns.
    with_goal = bool(cfg.get("goal_ante_mix")) or int(cfg.get("goal_ante") or 8) != 8
    type_hist = np.zeros(N_ACTION_TYPES, dtype=np.int64)
    big_hand = hand_dec = 0
    guard_n = 0
    env_fb = 0
    t0 = time.time()
    env_steps = 0
    for c0 in range(0, len(seeds), chunk):
        cs = list(seeds[c0:c0 + chunk])
        n = len(cs)
        vec = be.BalatroVecEnv(n, cfg, threads=threads)
        host, arrays = P.alloc_buffers(n)
        vec.bind_buffers(arrays)
        vec.reset_arrays(cs)
        dev = {k: torch.empty_like(host[k], device=device)
               for k in ("obs_f", "obs_i", "mask_b", "mask_i")}
        active = np.ones(n, dtype=bool)
        gone_step = np.full(n, -1, dtype=np.int64)
        held_b1 = np.full(n, -1, dtype=np.int64)
        blinds = np.zeros(n, dtype=np.int64)
        steps = np.zeros(n, dtype=np.int64)
        moves = np.zeros(n, dtype=np.int64)
        consec = np.zeros(n, dtype=np.int64)
        last_blind = np.zeros(n, dtype=np.int64)
        obs_host = P.obs_dict(arrays["obs_f"], arrays["obs_i"])
        build_seq = [[] for _ in range(n)]
        if shop_strategy is not None:
            shop_strategy.reset_chunk(n, cs)

            def replan(lanes, mask_rows):
                # the net again on `lanes` only, with narrowed masks (shop vetoes)
                idx = np.asarray(lanes)
                of_np, oi_np = arrays["obs_f"][idx], arrays["obs_i"][idx]
                oh = P.obs_dict(of_np, oi_np)
                kk = pick_k(int(token_counts_np(oh).max()), getattr(policy, "k_buckets", K_BUCKETS))
                t = {k: torch.from_numpy(np.ascontiguousarray(x)).to(device) for k, x in
                     (("obs_f", of_np), ("obs_i", oi_np), ("mask_b", mask_rows), ("mask_i", arrays["mask_i"][idx]))}
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None), \
                        policy.with_ext(pick_ext(needy_count_np(oh), len(idx))):
                    ipk, _ = policy.act_packed(P.obs_dict(t["obs_f"], t["obs_i"]),
                                               P.mask_dict(t["mask_b"], t["mask_i"]), greedy, k_tokens=kk)
                return ipk.cpu().numpy()
        while active.any():
            if auto:
                pts = np.nonzero(active & (arrays["build_point"] > 0))[0]
                if len(pts):
                    best = choose_build_goals(policy, arrays, pts, cand_codes, device=device, greedy=greedy,
                                              amp_dtype=amp_dtype)
                    vec.set_build_goals(pts.tolist(), best)
                    antes = vec.lane_progress()["ante"]
                    for i, g in zip(pts, best):
                        build_seq[i].append(f"{int(antes[i])}:{BUILD_NAMES[g]}")
            if guard_moves >= 0:
                arrays["mask_b"][consec >= guard_moves, _TYPE_OFF + A_MOVE_J] = 0
            if refuse_stickers:
                refuse_stickered_offers(arrays, refuse_stickers, refuse_min_jokers)
            if track_joker_id or protect_joker_id:
                jid = arrays["obs_i"][:, _JID["offset"]:_JID["offset"] + _JID["len"]]
                if protect_joker_id:
                    sm = arrays["mask_b"][:, _JSELL["offset"]:_JSELL["offset"] + _JSELL["len"]]
                    sm[jid == protect_joker_id] = 0
                    arrays["mask_b"][:, _TYPE_OFF + A_SELL_J] &= sm.any(1).astype(arrays["mask_b"].dtype)
                if track_joker_id:
                    has = (jid == track_joker_id).any(1)
                    newly = active & ~has & (gone_step < 0) & (steps > 0)
                    gone_step[newly] = steps[newly]
                    first_b1 = active & (blinds >= 1) & (held_b1 < 0)
                    held_b1[first_b1] = has[first_b1]
            if shop_strategy is not None:
                shop_strategy.before(arrays, active)
            cur_blind = arrays["obs_i"][:, _GID_OFF + 1]
            last_blind = np.where(cur_blind > 0, cur_blind, last_blind)
            k = pick_k(int(token_counts_np(obs_host).max()), getattr(policy, "k_buckets", K_BUCKETS))
            for key in dev:
                dev[key].copy_(host[key], non_blocking=True)
            obs = P.obs_dict(dev["obs_f"], dev["obs_i"])
            masks = P.mask_dict(dev["mask_b"], dev["mask_i"])
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None), \
                    policy.with_ext(pick_ext(needy_count_np(obs_host), n)):
                ipack, _ = policy.act_packed(obs, masks, greedy, k_tokens=k)
            ip = ipack.cpu().numpy()          # syncs: H2D done before the env overwrites
            if shop_strategy is not None:
                ip = shop_strategy.after(arrays, ip, active, replan, vec)
            a_type = np.ascontiguousarray(ip[:, IP_TYPE])
            # guard (the development log 29.23): an action type that the env's own mask forbids is replaced
            # by the env's fallback action and counted, instead of ending the panel in an error
            a_live = a_type >= 0
            a_bad = active & a_live & (arrays["mask_b"][np.arange(n), _TYPE_OFF + np.where(a_live, a_type, 0)] == 0)
            if a_bad.any():
                a_type[a_bad] = -1
                guard_n += int(a_bad.sum())
            ncards = (obs_host["hand"][:, :, C_PRESENT] > 0.5).sum(1)
            is_hand = active & ((a_type == A_PLAY) | (a_type == A_DISCARD))
            hand_dec += int(is_hand.sum())
            big_hand += int((is_hand & (ncards > 8)).sum())
            at = a_type[active]
            type_hist += np.bincount(at[at >= 0], minlength=N_ACTION_TYPES)
            moves += active & (a_type == A_MOVE_J)
            consec = np.where(a_type == A_MOVE_J, consec + 1, 0)
            steps += active
            env_steps += int(active.sum())
            if trace is not None:
                trace.pre(vec, arrays, a_type, ip, active, cs, steps)
            vec.step_arrays(a_type, np.ascontiguousarray(ip[:, IP_SUB]),
                            np.ascontiguousarray(ip[:, IP_PTR]),
                            np.ascontiguousarray(ip[:, IP_TGT:IP_TGT + MAX_TGT]),
                            np.ascontiguousarray(ip[:, IP_NTGT]))
            env_fb += int(arrays["fallback"][active].sum())      # the env took its own fallback action
            if trace is not None:
                trace.post(arrays, active)
            blinds += active & (arrays["blind_cleared"] > 0)
            done = (arrays["terminated"] > 0) | (arrays["truncated"] > 0)
            capped = active & ~done & (steps >= step_cap)
            for i in np.nonzero(active & (done | capped))[0]:
                trunc = bool(arrays["truncated"][i]) or bool(capped[i])
                lb = int(last_blind[i])
                # goal reached, not the engine's own win (which is set at ante 8 whatever the goal)
                reached = arrays["final_goal_reached" if "final_goal_reached" in arrays else "final_won"][i]
                row = dict(
                    seed=cs[i],
                    won=int(bool(reached) and not capped[i]),
                    final_ante=int(arrays["final_ante"][i]),
                    blinds=int(blinds[i]), steps=int(steps[i]), moves=int(moves[i]),
                    truncated=int(trunc),
                    last_blind=BLIND_KEYS[lb - 1] if 0 < lb <= len(BLIND_KEYS) else "",
                    **(dict(kit_gone_step=int(gone_step[i]), kit_held_b1=int(held_b1[i]))
                       if track_joker_id else {}))
                if with_goal:
                    row["goal"] = int(arrays["final_goal"][i])
                if with_build:
                    tp = np.asarray(vec.finished_type_plays()[i], dtype=np.int64)
                    type_tot += tp
                    top = int(np.argmax(tp)) if tp.sum() > 0 else -1
                    row.update(build=BUILD_NAMES[int(arrays["final_build"][i])],
                               build_end=BUILD_NAMES[int(arrays["final_build_end"][i])],
                               build_seq=" ".join(build_seq[i]),
                               plays=int(arrays["final_plays"][i]), build_plays=int(arrays["final_build_plays"][i]),
                               top_type=BUILD_NAMES[top + 1] if top >= 0 else "",
                               top_share=round(float(tp[top]) / float(tp.sum()), 4) if top >= 0 else 0.0)
                if shop_strategy is not None:
                    row.update(shop_strategy.row_extra(i))
                rows.append(row)
                active[i] = False
        if shop_strategy is not None:
            shop_strategy.flush_census(append=c0 > 0)
        if stats_out is not None:
            ts = np.asarray(vec.tactics_stats(), dtype=np.int64)
            if ts.size:
                prev = stats_out.get("tactics_stats")
                stats_out["tactics_stats"] = ts if prev is None else prev + ts
    dt = time.time() - t0
    rows.sort(key=lambda r: r["seed"])
    stats = dict(
        wall_s=dt, env_steps=env_steps, sps=env_steps / max(dt, 1e-9),
        action_mix={ACTION_NAMES[i]: float(type_hist[i]) / max(type_hist.sum(), 1)
                    for i in list(range(16)) + list(range(17, N_ACTION_TYPES)) if type_hist[i]},
        big_hand_frac=big_hand / max(hand_dec, 1),
    )
    if env_fb:
        stats["env_fallbacks"] = env_fb       # decisions where the env replaced the action (includes the guard's)
    if guard_n:
        stats["guard_fallbacks"] = guard_n
        print(f"  [guard] {guard_n} decisions had an action type the env's mask forbids; the env's fallback action was taken")
    if with_build:
        stats["type_plays"] = {BUILD_NAMES[k + 1]: int(v) for k, v in enumerate(type_tot)}
    return rows, stats


@torch.no_grad()
def choose_build_goals(policy, arrays, lanes, cand_codes, *, device, greedy=True, amp_dtype=None,
                       rows_per_pass: int = 512, tie_tol: float = 1e-4) -> list[int]:
    """`--build-goal auto`: for each lane in `lanes` (standing at the first Blind Select of an ante), the
    candidate goal code whose value-head estimate on the lane's current observation is highest. The
    observation is the lane's packed row with its `g_build` columns set to each candidate in turn; the
    masks are the lane's (they do not depend on the goal outside hand selection). Ties: the first
    candidate whose value is within `tie_tol` of the best (identical rows at different positions of a
    batch can differ in the last bits of a CPU matmul; a net without the build branch, whose value
    does not depend on the goal, therefore always keeps the first candidate)."""
    gb = _OF["g_build"]
    C = len(cand_codes)
    lanes = np.asarray(lanes)
    if not getattr(policy, "build_goals", False):
        # a net without the build branch: its value cannot depend on the goal
        return [int(cand_codes[0])] * len(lanes)
    vals = np.zeros(len(lanes) * C, dtype=np.float64)
    idx_all = np.repeat(lanes, C)                     # lane-major: row k * C + j = lane k, candidate j
    for r0 in range(0, len(idx_all), rows_per_pass):
        idx = idx_all[r0:r0 + rows_per_pass]
        of = np.ascontiguousarray(arrays["obs_f"][idx]).copy()
        of[:, gb["offset"]:gb["offset"] + gb["len"]] = 0.0
        for k in range(len(idx)):
            c = cand_codes[(r0 + k) % C]
            if c > 0:
                of[k, gb["offset"] + c - 1] = 1.0
        oi = np.ascontiguousarray(arrays["obs_i"][idx])
        oh = P.obs_dict(of, oi)
        kk = pick_k(int(token_counts_np(oh).max()), getattr(policy, "k_buckets", K_BUCKETS))
        t = {k: torch.from_numpy(np.ascontiguousarray(x)).to(device) for k, x in
             (("obs_f", of), ("obs_i", oi), ("mask_b", arrays["mask_b"][idx]), ("mask_i", arrays["mask_i"][idx]))}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None), \
                policy.with_ext(pick_ext(needy_count_np(oh), len(idx))):
            _, fp = policy.act_packed(P.obs_dict(t["obs_f"], t["obs_i"]),
                                      P.mask_dict(t["mask_b"], t["mask_i"]), greedy, k_tokens=kk)
        vals[r0:r0 + len(idx)] = fp[:, FP_VALUE].float().cpu().numpy()
    v = vals.reshape(len(lanes), C)
    best = np.argmax(v >= v.max(axis=1, keepdims=True) - tie_tol, axis=1)
    return [int(cand_codes[b]) for b in best]


def build_report(rows: list[dict], stats: dict | None = None) -> list[str]:
    """Summary lines of a build-goal evaluation (empty for rows without the build columns): per start
    goal, the win rate, mean ante and the share of plays of the goal's type; the auto choices; the
    plays per hand type over every run."""
    if not rows or "build" not in rows[0]:
        return []
    out = []
    for g in sorted({r["build"] for r in rows}, key=BUILD_NAMES.index):
        rs = [r for r in rows if r["build"] == g]
        plays = sum(int(r["plays"]) for r in rs)
        gp = sum(int(r["build_plays"]) for r in rs)
        out.append(f"  build {g}: n={len(rs)} win {np.mean([r['won'] for r in rs]):.4f} ante "
                   f"{np.mean([r['final_ante'] for r in rs]):.3f} plays {plays} of the goal's type "
                   f"{gp / max(plays, 1):.4f}" if g != "none" else
                   f"  build none: n={len(rs)} win {np.mean([r['won'] for r in rs]):.4f} ante "
                   f"{np.mean([r['final_ante'] for r in rs]):.3f} plays {plays}")
    if any(r.get("build_seq") for r in rows):
        ch: dict[str, int] = {}
        for r in rows:
            for x in str(r["build_seq"]).split():
                g = x.split(":", 1)[1]
                ch[g] = ch.get(g, 0) + 1
        tot = max(sum(ch.values()), 1)
        out.append("  auto choices (per decision): " + " ".join(f"{k} {v / tot:.3f}" for k, v in
                                                               sorted(ch.items(), key=lambda kv: -kv[1])))
    if stats and stats.get("type_plays"):
        tp = stats["type_plays"]
        tot = max(sum(tp.values()), 1)
        out.append("  plays by hand type: " + " ".join(f"{k} {v / tot:.3f}" for k, v in tp.items() if v))
    return out


def summarize(rows: list[dict]) -> dict:
    won = np.array([r["won"] for r in rows], dtype=np.float64)
    ante = np.array([r["final_ante"] for r in rows], dtype=np.float64)
    n = len(rows)
    p = float(won.mean()) if n else 0.0
    return dict(
        n=n, win=p, win_ci95=1.96 * (p * (1 - p) / max(n, 1)) ** 0.5,
        mean_ante=float(ante.mean()) if n else 0.0,
        mean_blinds=float(np.mean([r["blinds"] for r in rows])) if n else 0.0,
        mean_steps=float(np.mean([r["steps"] for r in rows])) if n else 0.0,
        truncated=int(sum(r["truncated"] for r in rows)),
        # (a start kit with Hieroglyph / Petroglyph can end a run at ante <= 0)
        death_ante=np.bincount(np.clip(ante[won == 0], 0, None).astype(int), minlength=10).tolist() if n else [],
    )


DEPTHS = (9, 10, 12, 16)


def depth_shares(rows: list[dict], depths=DEPTHS) -> dict:
    """Share of runs whose final ante is >= each depth (ante 9 = the engine's
    ante-8 win is behind them; read it with the goal in mind: a run that ends at
    its goal G has final ante G + 1)."""
    n = max(len(rows), 1)
    return {d: sum(r["final_ante"] >= d for r in rows) / n for d in depths}


def by_goal(rows: list[dict]) -> dict:
    """Per goal ante: n, goal-reached rate, mean final ante (rows with a `goal`)."""
    out: dict[int, dict] = {}
    for g in sorted({int(r["goal"]) for r in rows if r.get("goal", "") != ""}):
        rs = [r for r in rows if r.get("goal", "") != "" and int(r["goal"]) == g]
        out[g] = dict(n=len(rs), reached=sum(r["won"] for r in rs) / len(rs),
                      mean_ante=sum(r["final_ante"] for r in rs) / len(rs))
    return out


def goal_report(rows: list[dict]) -> list[str]:
    """Summary lines for runs with a goal above 8 (empty for default-goal runs,
    so their output is unchanged)."""
    goals = by_goal(rows)
    if not any(g > 8 for g in goals):
        return []
    lines = []
    if len(goals) > 1 or next(iter(goals)) != 8:
        lines.append("  by goal: " + "  ".join(
            f"G={g}: n={v['n']} reached {v['reached']:.4f} ante {v['mean_ante']:.2f}" for g, v in goals.items()))
    ds = depth_shares(rows)
    lines.append("  reached ante >= " + "  ".join(f"{d}: {v:.4f}" for d, v in ds.items())
                 + "   (share of all runs; final ante)")
    return lines


def paired(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Paired comparison B - A on the seeds both share (win and ante)."""
    a = {r["seed"]: r for r in rows_a}
    b = {r["seed"]: r for r in rows_b}
    keys = sorted(set(a) & set(b))
    dw = np.array([b[k]["won"] - a[k]["won"] for k in keys], dtype=np.float64)
    da = np.array([b[k]["final_ante"] - a[k]["final_ante"] for k in keys], dtype=np.float64)
    db = np.array([b[k]["blinds"] - a[k]["blinds"] for k in keys], dtype=np.float64)
    n = len(keys)
    se = lambda x: float(x.std(ddof=1) / n ** 0.5) if n > 1 else float("nan")  # noqa: E731
    return dict(n=n, d_win=float(dw.mean()), d_win_ci95=1.96 * se(dw),
                d_ante=float(da.mean()), d_ante_ci95=1.96 * se(da),
                d_blinds=float(db.mean()), d_blinds_ci95=1.96 * se(db),
                a_loss_b_win=int((dw > 0).sum()), a_win_b_loss=int((dw < 0).sum()))


def write_rows(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_rows(path: str | Path) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("won", "final_ante", "blinds", "steps", "truncated", "goal",
                      "kit_gone_step", "kit_held_b1", "strong_a4", "strong_end", "plays", "build_plays") + tuple(
                          k for k in r if k.startswith("f_")):
                if k in r and r[k] != "":
                    r[k] = int(r[k])
            out.append(r)
    return out


def shop_report(rows: list[dict], name: str) -> str:
    """One line: mean firings per game of each shop rule, STRONG joker at ante 4, top hand."""
    n = max(len(rows), 1)
    fires = {k[2:]: sum(int(r[k]) for r in rows) / n for k in rows[0] if k.startswith("f_")} if rows else {}
    a4 = [int(r["strong_a4"]) for r in rows if int(r["strong_a4"]) >= 0]
    tops = {}
    for r in rows:
        tops[r["top_hand"]] = tops.get(r["top_hand"], 0) + 1
    top = sorted(tops.items(), key=lambda kv: -kv[1])[:3]
    return (f"shop strategy {name!r}: fires/game " + " ".join(f"{k} {v:.2f}" for k, v in fires.items() if v)
            + f" | STRONG held at ante 4: {np.mean([x > 0 for x in a4]) if a4 else float('nan'):.3f} of {len(a4)}"
            + " | top hand " + ", ".join(f"{k or '-'} {v / n:.2f}" for k, v in top))


def eval_env_extra(env_json, pol, count_types=False):
    """The env config the command line asks for. An env-revision-5 net (obs_r5) plays revision 5 WITH the
    joker-order search (`auto_order`, log 24.5: such nets win 0.68 instead of 0.89 without it), unless
    `--env-json` says otherwise; revision-4 nets keep the old behaviour (nothing added)."""
    import json
    extra = json.loads(env_json) if env_json else ({"obs_version": 5 if pol.obs_r5 else 4} if pol.obs_v4 else None)
    if pol.obs_r5:
        extra = dict(extra or {})
        extra.setdefault("auto_order", True)
    if count_types:
        extra = dict(extra or {})
        extra.setdefault("reward_type_play", {"high_card": 0.0})
    return extra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--panel", default="SOLVE", choices=list(PANELS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--unlock", default="random")
    ap.add_argument("--deck", default="")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--guard-moves", type=int, default=2, help="-1 = no guard")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--env-json", default="", help='extra env config, e.g. {"obs_version": 4}')
    ap.add_argument("--obs-version", type=int, default=0, choices=[0, 3, 4, 5],
                    help="0 = as the checkpoint was trained; 5 = run it in env revision 5 (a revision-4 "
                         "net loads with zero-initialised additions)")
    ap.add_argument("--refuse-stickers", default="",
                    help="comma list of eternal,perishable,rental: never take such an offer (obs v4)")
    ap.add_argument("--refuse-min-jokers", type=int, default=0,
                    help="apply --refuse-stickers only once this many jokers are owned")
    ap.add_argument("--vram-fraction", type=float, default=0.0)
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu (slow; the smoke runs of a net-less machine)")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="", help="rows csv to compare against (paired)")
    ap.add_argument("--shop-strategy", default="",
                    help="shop_strategies name ('none', 'mult', 'mult+bank+hunt', ...); empty = plain path")
    ap.add_argument("--shop-params", default="", help="JSON object (or file) overriding shop_strategies.PARAMS")
    ap.add_argument("--census", default="", help="with --shop-strategy: write one CSV row per shop decision here")
    ap.add_argument("--torch-threads", type=int, default=0, help="torch intra-op threads (0 = torch's default)")
    ap.add_argument("--count-types", action="store_true",
                    help="also count the plays per scored hand type and print their shares (env key reward_type_play "
                         "with all-zero bonuses: the games and the rewards are those of the plain panel)")
    ap.add_argument("--build-goal", default="",
                    help="play the whole panel under this build goal (docs/BUILD_GOALS.md: none, high_card, pair, "
                         "two_pair, three_of_a_kind, straight, flush, full_house, four_of_a_kind, ... any hand type), "
                         "or 'auto': at the first Blind Select of every ante the value head picks the goal among "
                         "--build-candidates")
    ap.add_argument("--build-candidates", default=",".join(AUTO_CANDIDATES),
                    help="comma list of the goals --build-goal auto chooses among (the first wins ties)")
    ap.add_argument("--pv-prior-override", type=float, default=None,
                    help="evaluate with the play head's score-preview weight (the --pv-prior skip weight on "
                         "'log-score below the best play') set to this value instead of the checkpoint's "
                         "(for a sweep; docs/WALL_STARTS.md). Needs an obs-v4 / revision-5 net")
    args = ap.parse_args()

    from resguard import lower_priority
    lower_priority()
    device = torch.device(args.device)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    strat = None
    if args.shop_strategy:
        from shop_strategies import ShopStrategy, parse_params
        strat = ShopStrategy(args.shop_strategy, parse_params(args.shop_params), census=args.census or None)
    if args.vram_fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    pol = load_policy(args.ckpt, device, args.obs_version or None)
    if args.build_goal:
        print(f"  build goal {args.build_goal}" + (f" among {args.build_candidates}" if args.build_goal == "auto" else "")
              + ("" if pol.build_goals else " (this net has no build branch: it plays without knowing the goal)"))
    if args.pv_prior_override is not None:
        old = set_play_prior(pol, args.pv_prior_override)
        print(f"  play preview weight: {old:g} in the checkpoint, evaluated at {args.pv_prior_override:g}")
    rows, st = run_panel(
        pol, panel_seeds(args.panel, args.n, args.first), device=device,
        stake=args.stake, unlock=args.unlock, deck=args.deck or None,
        greedy=not args.sample, guard_moves=args.guard_moves,
        amp_dtype=torch.bfloat16 if args.amp == "bf16" else None,
        threads=args.threads, chunk=args.chunk,
        refuse_stickers=tuple(x for x in args.refuse_stickers.split(",") if x),
        refuse_min_jokers=args.refuse_min_jokers,
        env_extra=eval_env_extra(args.env_json, pol, args.count_types), shop_strategy=strat,
        **(dict(build_goal=args.build_goal,
                build_candidates=tuple(x for x in args.build_candidates.split(",") if x))
           if args.build_goal else {}))
    s = summarize(rows)
    print(f"{Path(args.ckpt).name} {args.panel}[{args.first}:{args.first + args.n}] stake={args.stake} "
          f"unlock={args.unlock} deck={args.deck or 'red'} {'sampled' if args.sample else 'greedy'} "
          f"guard={args.guard_moves}")
    print(f"  win {s['win']:.4f} +/- {s['win_ci95']:.4f}  ante {s['mean_ante']:.3f}  blinds {s['mean_blinds']:.2f}"
          f"  steps/game {s['mean_steps']:.0f}  truncated {s['truncated']}")
    print(f"  death-ante (losses): {s['death_ante']}")
    for line in goal_report(rows):
        print(line)
    for line in build_report(rows, st):
        print(line)
    print(f"  action mix: { {k: round(v, 4) for k, v in st['action_mix'].items()} }")
    print(f"  hand>8 decisions: {st['big_hand_frac']:.4f}   {st['env_steps']:,} env-steps in {st['wall_s']:.0f}s "
          f"({st['sps']:,.0f}/s)")
    if strat is not None:
        print("  " + shop_report(rows, args.shop_strategy))
    if args.out:
        write_rows(rows, args.out)
    if args.compare:
        c = paired(read_rows(args.compare), rows)
        print(f"  paired vs {Path(args.compare).name} (n={c['n']}): d_win {c['d_win']:+.4f} +/- {c['d_win_ci95']:.4f}  "
              f"d_ante {c['d_ante']:+.3f} +/- {c['d_ante_ci95']:.3f}  flips +{c['a_loss_b_win']}/-{c['a_win_b_loss']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
