"""Reverse-curriculum PPO for the Gold exponential-engine plateau.

docs/GOLD_WALL_FINDINGS.md ("Reverse-curriculum result") proved the flat Gold
reward plateau is crossable by SEEDING START STATES: from a (near-)built engine
the ~1e7 payoff is densely discoverable, and the payoff creates learnable
gradient for the immediately-preceding build decision. This script is the
training loop that turns that mechanism into learning.

DESIGN (all reward stays OUTCOME-ONLY — win / blind cleared; NO shaping):
  The env reward is the default outcome reward (blind_base * ante/win_ante on a
  clear, win_bonus on a win, loss_frac on death). The curriculum changes ONLY
  the START STATE, via BalatroVecEnv.set_rung_curriculum, which calls the
  fidelity-safe debug_build state injector on a fraction of (auto-)resets.

  The trick that makes "score" an OUTCOME (not a shaped means): each rung seeds
  the setup against a HIGH-ANTE blind wall (~5e5-1e6 chips). A dormant / wrong
  build scores ~1e5 and FAILS the wall (loss); a fired engine scores ~1e7 and
  CLEARS it (blind_base + possible win). So "did you build/position/acquire
  correctly" is read out purely as the binary outcome "did you clear the blind".

RUNGS (easy -> hard; earlier rungs need more agent-built setup):
  R0  full engine pre-built & correctly positioned  -> just PLAY the hand.
  R1  all pieces present but MIS-ORDERED (copier not next to x-mult)
                                                    -> learn the MoveJoker.
  R2  one key piece (Baron) MISSING but buyable in a seeded shop
                                                    -> ACQUIRE it, then clear.

SCHEDULE (the back-chain): start on R0, and as each rung is mastered (greedy
clear-rate >= thresh) shift probability mass to the next-earlier rung. All
three rungs are evaluated (greedy) every eval so we get a learning curve per
rung and can see the curriculum advance.

Usage (box):
  python train_curriculum.py --run-dir /workspace/balatro/training/rc1 \
      --resume /workspace/balatro/training/priors/run9_gold_latest.pt \
      --n-envs 512 --total-steps 40000000
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
from policy import BalatroPolicy, MAX_TGT, actions_to_dicts, count_params  # noqa: E402
import train_v2 as tv  # reuse OBS_SPECS/MASK_SPECS/to_torch/fill_fallbacks  # noqa: E402

OBS_SPECS, MASK_SPECS = tv.OBS_SPECS, tv.MASK_SPECS
to_torch, fill_fallbacks = tv.to_torch, tv.fill_fallbacks

# --------------------------------------------------------------------------
# Rung definitions. Hand entries / deck entries are (rank, enhancement, suit).
# The proven engine (docs/GOLD_WALL_FINDINGS): jokers [Mime, Blueprint, Baron]
# with 7 held Steel Kings scores 1.74e8; mis-ordered it is dormant (1.3e5); one
# MoveJoker revives it (1.75e7).
# --------------------------------------------------------------------------
KING = 13
# Hand-rung wall calibration (measured, Gold stake, full unlock):
#   R1 mis-ordered best possible play = 5.97e5 ; repositioned = 1.74e8.
#   ante-10 small-blind wall = 2.2e6 sits BETWEEN them, so the ONLY way to clear
#   R1 is to reposition (the gradient we want); R0 (1.74e8) clears trivially.
RUNG_ANTE = 10
# R2 boss wall (ante-9 bl_ox = 9.2e5) sits between no-Baron (3.83e4) and
# with-Baron (3.7e8): the only way to clear is to ACQUIRE Baron.
R2_ANTE = 9


def _steel_kings(n):
    return [(KING, "steel", "spades") for _ in range(n)]


def _raw_kings(n):
    return [(KING, "none", "spades") for _ in range(n)]


# throwaway to play + 7 Kings to HOLD (Baron scores held Kings)
_HAND = [(2, "none", "spades")] + _steel_kings(7)
# R3 raw variant: same Kings but UNCONVERTED (Baron fires weakly ~6e5; must be
# Steel-converted with the seeded Chariots to clear the wall).
_RAW_HAND = [(2, "none", "spades")] + _raw_kings(7)

# R3 wall (measured, Gold/full): raw held-King single play = 5.97e5, and the
# 4-hand raw-accumulation ceiling ~= 2.4e6. S(k steel Kings): S(2)=3.02e6,
# S(3)=6.80e6, S(4)=1.53e7. A wall of 4.0e6 sits ABOVE the raw ceiling (so no
# no-convert grind clears) and below S(3) single-play (so >=3 conversions, or
# 2 conversions + accumulation, clears) -> the ONLY way through is USING the
# Chariot tarots to Steel-convert. Placed via the exact-wall override (integer
# antes quantise 2.2e6 -> 2.9e7, straddling the target).
R3_WALL = 4.0e6
# R4 economy: bl_ox at ante 10 = 4.4e6. Measured: buy Blueprint+Baron -> 3.73e8
# (CLEAR); only Baron -> 1.28e6 (FAIL); only Blueprint -> 1.04e4 (FAIL). With
# $20, Blueprint($10)+Baron($8)=$18 fits but ANY decoy ($4-7) first leaves < $18
# -> both no longer affordable. So the agent must buy exactly the two pieces (in
# copier-left order) and SKIP the distractors.
R4_ANTE = 10

R0 = {  # correctly positioned: Blueprint(idx1) copies Baron(idx2) -> fires now
    "kind": "hand", "ante": RUNG_ANTE,
    "jokers": ["j_mime", "j_blueprint", "j_baron"], "hand": _HAND,
}
R1 = {  # mis-ordered: engine dormant until a MoveJoker puts Blueprint by Baron
    "kind": "hand", "ante": RUNG_ANTE,
    "jokers": ["j_baron", "j_mime", "j_blueprint"], "hand": _HAND,
}
R2 = {  # Baron missing but buyable; buying appends -> [Mime,Blueprint,Baron] ok
    "kind": "shop", "ante": R2_ANTE, "dollars": 20.0, "boss": "bl_ox",
    "jokers": ["j_mime", "j_blueprint"], "shop_jokers": ["j_baron"],
    "deck": _steel_kings(18),
}
R3 = {  # THE deck-conversion rung: engine present+positioned, deck NOT steel;
        # must USE the 4 Chariots to Steel-convert held Kings, then fire.
    "kind": "hand", "ante": RUNG_ANTE, "wall": R3_WALL,
    "jokers": ["j_mime", "j_blueprint", "j_baron"], "hand": _RAW_HAND,
    "consumables": ["c_chariot"] * 4,
}
R4 = {  # cross-piece economy: only Mime owned; buy Blueprint+Baron across a
        # money-constrained shop (2 decoys present) -> assemble, then clear.
    "kind": "shop", "ante": R4_ANTE, "dollars": 20.0, "boss": "bl_ox",
    "jokers": ["j_mime"],
    "shop_jokers": ["j_blueprint", "j_baron", "j_bull", "j_stuntman"],
    "deck": _steel_kings(18),
}
RUNGS = [R0, R1, R2, R3, R4]
RUNG_NAMES = ["R0_positioned", "R1_misordered", "R2_acquire",
              "R3_convert", "R4_economy"]
NR = len(RUNGS)

# Reverse-curriculum phases (back-chain). Warm-started from the R0/R1/R2-solved
# prior, so we start focused on R3 (keeping small mass on the mastered rungs to
# retain them), advance to R4 once R3 is learned. Each phase's probs are over
# RUNGS; leftover mass = normal reset. gate=(rung_idx, clear_thresh) or None.
PHASES = [
    # verify the warm-start still clears R0/R1/R2, then move to R3
    {"probs": [0.05, 0.05, 0.20, 0.60, 0.0], "gate": (2, 0.85)},
    # R3 focus; advance to R4 once deck-conversion is learned
    {"probs": [0.05, 0.05, 0.10, 0.55, 0.25], "gate": (3, 0.80)},
    # R4 focus; retain the earlier rungs
    {"probs": [0.05, 0.05, 0.10, 0.25, 0.55], "gate": None},
]


@torch.no_grad()
def eval_rung(policy, device, amp_dtype, spec, n_envs, n_episodes, stake,
              rng, max_steps=25) -> dict:
    """Greedy clear-rate from a seeded rung state.

    A rung's seeded blind is the FIRST blind of the episode, so "cleared the
    seeded wall" == "at least one blind_cleared before the episode ended". Also
    returns win-rate (final_won) and mean peak single-play score.
    """
    policy.eval()
    vec = be.BalatroVecEnv(n_envs, {"unlock_mode": "full", "stake": stake,
                                    "max_steps": max_steps})
    vec.set_rung_curriculum([spec], [1.0])
    obs_np, mask_np, _ = vec.reset([rng.getrandbits(31) for _ in range(n_envs)])
    cleared = np.zeros(n_envs, dtype=bool)
    peak = np.zeros(n_envs, dtype=np.float64)
    res_clear, res_win, res_peak = [], [], []
    nfb = [0]
    it = 0
    while len(res_clear) < n_episodes and it < 4000:
        obs_t = to_torch(obs_np, OBS_SPECS, device)
        mask_t = to_torch(mask_np, MASK_SPECS, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            out = policy.act(obs_t, mask_t, greedy=True)
        dicts = actions_to_dicts(
            out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
            out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
            out["a_ntgt"].cpu().numpy(),
            np.asarray(obs_np["consumables_id"]), np.asarray(obs_np["pack_id"]))
        fill_fallbacks(dicts, vec, nfb)
        obs_np, _r, term, trunc, mask_np, infos = vec.step(dicts)
        done = np.asarray(term) | np.asarray(trunc)
        for i in range(n_envs):
            inf = infos[i]
            if inf.get("blind_cleared", False):
                cleared[i] = True
            lp = inf.get("last_play")
            if lp:
                peak[i] = max(peak[i], float(lp.get("score", 0.0)))
            if done[i]:
                res_clear.append(bool(cleared[i]))
                res_win.append(bool(inf.get("final_won", False)))
                res_peak.append(float(peak[i]))
                cleared[i] = False
                peak[i] = 0.0
        it += 1
    policy.train()
    return dict(
        clear=float(np.mean(res_clear)) if res_clear else 0.0,
        win=float(np.mean(res_win)) if res_win else 0.0,
        peak=float(np.median(res_peak)) if res_peak else 0.0,
        n=len(res_clear),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="training/rc1")
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--rollout-len", type=int, default=64)
    ap.add_argument("--total-steps", type=int, default=40_000_000)
    ap.add_argument("--minibatch-size", type=int, default=8192)
    ap.add_argument("--n-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--eval-envs", type=int, default=128)
    ap.add_argument("--eval-episodes", type=int, default=256)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=25,
                    help="episode time limit (truncation). The rungs need only "
                         "a few decisions (R0 play; R1 move+play; R2 buy+end+"
                         "select+play); a short bound resolves the move-joker "
                         "stall attractor so outcome reward is reached quickly. "
                         "A time limit, NOT reward shaping (reward stays "
                         "outcome-only).")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--amp", type=str, default="bf16",
                    choices=["off", "bf16", "fp16"])
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--d-trunk", type=int, default=1024)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-advance", action="store_true",
                    help="pin phase 0 mixture of all three rungs (ablation: "
                         "train all rungs concurrently, no back-chain schedule)")
    ap.add_argument("--mix-probs", type=str, default="",
                    help="comma probs over R0,R1,R2 to pin a fixed mixture "
                         "(overrides the phase schedule)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    print(f"run dir: {run_dir}\nconfig: {vars(args)}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    amp_dtype = {"off": None, "bf16": torch.bfloat16,
                 "fp16": torch.float16}[args.amp]

    N, T = args.n_envs, args.rollout_len
    batch_size = N * T
    assert batch_size % args.minibatch_size == 0

    # When warm-starting, adopt the checkpoint's architecture so the state_dict
    # loads cleanly. Some priors carry a STALE `config` (recorded CLI defaults,
    # not the real build — e.g. rc_curriculum_r0r1r2 says d_model=192/n_heads=6
    # but the weights are 256/8), so INFER the arch from the weight shapes; fall
    # back to the config, then the CLI defaults.
    arch = dict(d_model=args.d_model, n_layers=args.n_layers,
                n_heads=args.n_heads, d_ff=args.d_ff, d_trunk=args.d_trunk)
    resume_ck = None
    if args.resume:
        resume_ck = torch.load(args.resume, map_location=device,
                               weights_only=False)
        sd = resume_ck["model"]
        ck_cfg = resume_ck.get("config", {})
        for k in arch:
            if ck_cfg.get(k) is not None:
                arch[k] = ck_cfg[k]
        # Override with values read directly from the weights (authoritative).
        try:
            arch["d_model"] = sd["out_norm.bias"].shape[0]
            arch["d_ff"] = sd["encoder.layers.0.linear1.weight"].shape[0]
            arch["d_trunk"] = sd["trunk.0.weight"].shape[0]
            arch["n_layers"] = len(
                [k for k in sd if k.endswith(".self_attn.in_proj_weight")])
            # n_heads isn't in the weights; keep config/CLI if it divides
            # d_model, else default to 8 (the run9/rc lineage).
            if arch["d_model"] % arch["n_heads"] != 0:
                arch["n_heads"] = 8
        except KeyError as e:
            print(f"[warn] arch inference from weights skipped: {e}", flush=True)
        print(f"warm-start arch (from weights) {args.resume}: {arch}",
              flush=True)

    policy = BalatroPolicy(**arch).to(device)
    print(f"policy parameters: {count_params(policy):,}", flush=True)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    global_step = 0
    if resume_ck is not None:
        policy.load_state_dict(resume_ck["model"])
        print(f"warm-started from {args.resume}", flush=True)

    # ---- curriculum state ----
    fixed_mix = None
    if args.mix_probs:
        fixed_mix = [float(x) for x in args.mix_probs.split(",")]
    phase = 0

    def phase_probs(ph):
        if fixed_mix is not None:
            return fixed_mix
        if args.no_advance:
            return [1.0 / NR] * NR
        return PHASES[ph]["probs"]

    vec = be.BalatroVecEnv(N, {"unlock_mode": "full", "stake": args.stake,
                               "max_steps": args.max_steps})
    vec.set_rung_curriculum(RUNGS, phase_probs(phase))
    print(f"[curriculum] phase {phase} probs={phase_probs(phase)}", flush=True)

    rng = random.Random(int.from_bytes(os.urandom(8), "little"))
    obs_np, mask_np, _ = vec.reset([rng.getrandbits(31) for _ in range(N)])
    obs_t = to_torch(obs_np, OBS_SPECS, device)
    mask_t = to_torch(mask_np, MASK_SPECS, device)

    # rollout storage
    st_obs = {k: torch.zeros((T, *obs_t[k].shape), dtype=obs_t[k].dtype,
                             device=device) for k in OBS_SPECS}
    st_mask = {k: torch.zeros((T, *mask_t[k].shape), dtype=mask_t[k].dtype,
                              device=device) for k in MASK_SPECS}
    st_atype = torch.zeros((T, N), dtype=torch.long, device=device)
    st_asub = torch.zeros((T, N), dtype=torch.long, device=device)
    st_aptr = torch.zeros((T, N), dtype=torch.long, device=device)
    st_atgt = torch.zeros((T, N, MAX_TGT), dtype=torch.long, device=device)
    st_antgt = torch.zeros((T, N), dtype=torch.long, device=device)
    st_valid = torch.zeros((T, N), device=device)
    st_logp = torch.zeros((T, N), device=device)
    st_val = torch.zeros((T, N), device=device)
    st_rew = torch.zeros((T, N), device=device)
    st_done = torch.zeros((T, N), device=device)

    # per-rung running clear-rate from the TRAIN stream (final_rung in info).
    # A hand rung's seeded blind is the FIRST blind, and the episode continues
    # (and usually later loses) after clearing it, so we must accumulate "ever
    # cleared a blind this episode" per env rather than read the terminal step.
    rung_ep = [[] for _ in range(NR)]
    train_cleared = np.zeros(N, dtype=bool)

    eval_csv = run_dir / "rung_eval.csv"
    with open(eval_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            ["timesteps", "phase"]
            + [f"r{k}_clear" for k in range(NR)]
            + [f"r{k}_win" for k in range(NR)]
            + [f"r{k}_peak" for k in range(NR)])

    n_fallback = [0]
    last_eval = 0
    t_start = time.time()
    update = 0

    def save_ckpt(name):
        torch.save({"model": policy.state_dict(), "global_step": global_step,
                    "config": vars(args)}, run_dir / "checkpoints" / name)

    def do_eval():
        nonlocal phase
        evals = [eval_rung(policy, device, amp_dtype, RUNGS[k],
                           args.eval_envs, args.eval_episodes, args.stake,
                           rng, args.max_steps) for k in range(NR)]
        wall = (time.time() - t_start) / 60
        print(f"[eval @{global_step:,} {wall:.0f}m ph{phase}] " + " | ".join(
            f"{RUNG_NAMES[k]}: clear={evals[k]['clear']:.3f} "
            f"win={evals[k]['win']:.3f} peak={evals[k]['peak']:.2e}"
            for k in range(NR)), flush=True)
        with open(eval_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [global_step, phase]
                + [f"{evals[k]['clear']:.4f}" for k in range(NR)]
                + [f"{evals[k]['win']:.4f}" for k in range(NR)]
                + [f"{evals[k]['peak']:.3e}" for k in range(NR)])
        # advance the reverse curriculum when the gating rung is mastered
        if fixed_mix is None and not args.no_advance:
            gate = PHASES[phase]["gate"]
            if gate is not None and evals[gate[0]]["clear"] >= gate[1]:
                phase += 1
                vec.set_rung_curriculum(RUNGS, phase_probs(phase))
                print(f">>> ADVANCE to phase {phase} probs={phase_probs(phase)} "
                      f"@step {global_step:,}", flush=True)

    # baseline eval at step 0 (untrained-from-prior) so every rung curve starts
    # from its true starting point before any curriculum training.
    do_eval()

    while global_step < args.total_steps:
        update += 1
        # ---- rollout ----
        for t in range(T):
            for k in OBS_SPECS:
                st_obs[k][t] = obs_t[k]
            for k in MASK_SPECS:
                st_mask[k][t] = mask_t[k]
            with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=amp_dtype,
                    enabled=amp_dtype is not None):
                out = policy.act(obs_t, mask_t)
            st_atype[t] = out["a_type"]; st_asub[t] = out["a_sub"]
            st_aptr[t] = out["a_ptr"]; st_atgt[t] = out["a_tgt"]
            st_antgt[t] = out["a_ntgt"]; st_valid[t] = out["valid"].float()
            st_logp[t] = out["logp"].float(); st_val[t] = out["value"].float()

            dicts = actions_to_dicts(
                out["a_type"].cpu().numpy(), out["a_sub"].cpu().numpy(),
                out["a_ptr"].cpu().numpy(), out["a_tgt"].cpu().numpy(),
                out["a_ntgt"].cpu().numpy(),
                np.asarray(obs_np["consumables_id"]),
                np.asarray(obs_np["pack_id"]))
            fill_fallbacks(dicts, vec, n_fallback)
            obs_np, rew, term, trunc, mask_np, infos = vec.step(dicts)
            rew = np.asarray(rew)
            done = np.asarray(term) | np.asarray(trunc)
            # bank per-rung train-stream clears (final_rung tag on episode end)
            for i in range(N):
                if infos[i].get("blind_cleared", False):
                    train_cleared[i] = True
                if done[i]:
                    fr = int(infos[i].get("final_rung", -1))
                    if 0 <= fr < NR:
                        rung_ep[fr].append(bool(train_cleared[i]))
                        if len(rung_ep[fr]) > 2000:
                            rung_ep[fr] = rung_ep[fr][-2000:]
                    train_cleared[i] = False
            st_rew[t] = torch.as_tensor(rew, dtype=torch.float32, device=device)
            st_done[t] = torch.as_tensor(done, dtype=torch.float32,
                                         device=device)
            obs_t = to_torch(obs_np, OBS_SPECS, device)
            mask_t = to_torch(mask_np, MASK_SPECS, device)
            global_step += N

        # ---- GAE ----
        with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=amp_dtype,
                enabled=amp_dtype is not None):
            next_val = policy.act(obs_t, mask_t)["value"].float()
        adv = torch.zeros_like(st_rew)
        lastgae = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            nnt = 1.0 - st_done[t]
            nv = next_val if t == T - 1 else st_val[t + 1]
            delta = st_rew[t] + args.gamma * nv * nnt - st_val[t]
            lastgae = delta + args.gamma * args.gae_lambda * nnt * lastgae
            adv[t] = lastgae
        ret = adv + st_val

        # ---- PPO update ----
        b_obs = {k: v.flatten(0, 1) for k, v in st_obs.items()}
        b_mask = {k: v.flatten(0, 1) for k, v in st_mask.items()}
        b_act = {"a_type": st_atype.flatten(), "a_sub": st_asub.flatten(),
                 "a_ptr": st_aptr.flatten(), "a_tgt": st_atgt.flatten(0, 1),
                 "a_ntgt": st_antgt.flatten()}
        b_valid = st_valid.flatten(); b_logp = st_logp.flatten()
        b_adv = adv.flatten(); b_ret = ret.flatten()
        idx = torch.randperm(batch_size, device=device)
        pi_l, v_l, ent_l = [], [], []
        for _ in range(args.n_epochs):
            for mb0 in range(0, batch_size, args.minibatch_size):
                mb = idx[mb0:mb0 + args.minibatch_size]
                mo = {k: v[mb] for k, v in b_obs.items()}
                mm = {k: v[mb] for k, v in b_mask.items()}
                ma = {k: v[mb] for k, v in b_act.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                    enabled=amp_dtype is not None):
                    ev = policy.evaluate(mo, mm, ma)
                new_logp = ev["logp"].float(); entropy = ev["entropy"].float()
                new_val = ev["value"].float(); w = b_valid[mb]
                logratio = new_logp - b_logp[mb]; ratio = logratio.exp()
                madv = b_adv[mb]
                madv = (madv - madv.mean()) / (madv.std() + 1e-8)
                pg1 = -madv * ratio
                pg2 = -madv * torch.clamp(ratio, 1 - args.clip_coef,
                                          1 + args.clip_coef)
                n_w = w.sum().clamp(min=1.0)
                pg_loss = (torch.max(pg1, pg2) * w).sum() / n_w
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = (entropy * w).sum() / n_w
                loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * v_loss
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),
                                               args.max_grad_norm)
                optim.step()
                pi_l.append(pg_loss.item()); v_l.append(v_loss.item())
                ent_l.append(ent_loss.item())

        tr = [np.mean(r[-500:]) if r else 0.0 for r in rung_ep]
        sps = int(global_step / max(time.time() - t_start, 1e-6))
        tr_str = " ".join(f"R{k} {tr[k]:.2f}" for k in range(NR))
        print(f"upd {update:4d} | step {global_step:>11,} | {sps:,} sps | "
              f"ph {phase} | train-clear {tr_str} | "
              f"pi {np.mean(pi_l):+.3f} v {np.mean(v_l):.3f} "
              f"ent {np.mean(ent_l):.3f} | fb {n_fallback[0]}", flush=True)

        # ---- eval + phase advance ----
        if global_step - last_eval >= args.eval_every:
            last_eval = global_step
            do_eval()
            save_ckpt("latest.pt")

    save_ckpt("final.pt")
    print("CURRICULUM TRAINING DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
