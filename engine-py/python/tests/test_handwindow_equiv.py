"""D2: the hand window grew from 8 to 10 slots; hands of <= 8 cards and old
checkpoints must be untouched.

The reference `ref/handwindow_ref_v4a.npz` was recorded from the PRE-CHANGE
build (see ref/record_ref.py): 8 groups of envs (plain + The House / Cerulean
Bell / The Wheel / The Fish / The Mark / The Hook / The Psychic forced) played
for 260 steps by the v4a checkpoint, with per-(step, env) digests of every
observation and mask field, the action arrays, and ~700 exact states with the
net's outputs.

1. REPLAY: the recorded actions are replayed through the current build. While an
   env has never held more than 8 cards, every obs / mask field digest equals the
   recorded one bit for bit (`sub_play` over its first 218 rows; the new rows are
   zero). With `precise_facedown=false` that includes the states with a face-down
   card in hand; with the default (precise) rule those states are skipped, since
   the preview there is allowed to show more (D4), and checked separately: only
   `sub_play` / `g_pv` may differ and only by showing rows that were blank.
2. NET: model_300M.pt (env json {"obs_version": 4, "auto_order": true}) computes
   the same greedy actions and the same log-probs / entropy / values (to float
   tolerance) on the recorded states, with no new parameters.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "ref"))

import balatro_env as be  # noqa: E402
import packed as P  # noqa: E402
import policy as PO  # noqa: E402
import refkit  # noqa: E402

REF = HERE / "ref" / "handwindow_ref_v4a.npz"
CKPT = Path(os.environ.get(
    "BALATRO_REF_CKPT",
    str(HERE.parents[2] / "training" / "local" / "v4a" / "checkpoints" / "model_300M.pt")))
# also look in the parent directories (a git worktree sits below the main checkout)
if not CKPT.exists():
    for up in HERE.parents:
        cand = up / "training" / "local" / "v4a" / "checkpoints" / "model_300M.pt"
        if cand.exists():
            CKPT = cand
            break

pytestmark = pytest.mark.skipif(not REF.exists(), reason="reference file missing")


@pytest.fixture(scope="module")
def ref():
    z = np.load(REF)
    meta = json.loads(bytes(z["meta"]).decode())
    return z, meta


# JOKER-BRANCH SWEEP (2026-11): the reference was recorded before the sweep's engine fixes. Exactly these
# 7 of the 336 recorded envs leave the recording, at the step given (the first one whose digests differ),
# because the real game behaves differently from the old engine there (the development log section 14):
#   HW0_023, HW0_058   Bull + Business Card: Bull reads dollars + dollar_buffer (in-play payouts)
#   HW0_035, HW4_013,  Bootstraps never scored before (and read dollars + dollar_buffer)
#   HW5_003
#   HW2_020, HW3_014   Hallucination's Tarot is created AFTER the pack's own cards
# Proof that these are the whole difference: with the extension built `--features legacy_sweep_fixes`
# (and the review table below: `legacy_review_fixes`) every env matches the recording in every step and this table is never used. From the listed step on an
# env is no longer compared and plays the env's own first legal action (a_type = -1), since the recorded
# actions can be illegal in the changed state; every other env is compared exactly as before.
SWEEP_DIVERGED = {
    "plain": {"HW0_023": 75, "HW0_058": 76, "HW0_035": 251},
    "bell": {"HW2_020": 228},
    "wheel": {"HW3_014": 75},
    "fish": {"HW4_013": 35},
    "mark": {"HW5_003": 125},
}


# ADVERSARIAL REVIEW (2026-11): 45 more recorded envs leave the recording, all in the `hand` observation, at the
# step given. Cause (the only one): `Card:set_ability` rebuilds `ability` (card.lua:276-298), so an enhancement
# Tarot / Midas Mask / Vampire drops the card's `played_this_ante` mark (The Pillar's), which the hand rows carry
# as a feature (C_PLAYED_ANTE); the old engine kept the mark. Proof: with the extension built `--features
# legacy_sweep_fixes,legacy_review_fixes` every env matches the recording and neither table is used; built with
# only `legacy_review_played_mark` (plus nothing else) exactly the 7 sweep envs above diverge, with
# `legacy_review_debuff_refresh` / `_plant_pareidolia` / `_bean` alone all 52 still do (those fixes move none).
REVIEW_DIVERGED = {
    "plain": {"HW0_001": 50, "HW0_009": 41, "HW0_012": 233, "HW0_030": 202, "HW0_036": 176, "HW0_037": 67, "HW0_038": 131, "HW0_046": 196, "HW0_055": 67, "HW0_063": 180},
    "house": {"HW1_008": 126, "HW1_014": 158, "HW1_016": 215, "HW1_024": 220, "HW1_026": 251, "HW1_030": 171, "HW1_036": 119},
    "bell": {"HW2_015": 76, "HW2_019": 37, "HW2_028": 140, "HW2_044": 162},
    "wheel": {"HW3_008": 100, "HW3_023": 121, "HW3_027": 195, "HW3_039": 161, "HW3_042": 71, "HW3_045": 78, "HW3_047": 235},
    "fish": {"HW4_004": 89, "HW4_007": 78, "HW4_021": 90},
    "mark": {"HW5_009": 211, "HW5_014": 189, "HW5_015": 45, "HW5_024": 206, "HW5_030": 216},
    "hook": {"HW6_000": 169, "HW6_001": 147, "HW6_011": 102, "HW6_029": 53, "HW6_031": 156},
    "psychic": {"HW7_001": 215, "HW7_014": 144, "HW7_015": 214, "HW7_022": 148},
}


def _replay(ref, precise: bool, threads=2):
    z, meta = ref
    keys = refkit.ALL_KEYS
    k_sub = keys.index("sub_play")
    compared = skipped_fd = 0
    soft = {"rows_added": 0, "other_diff": 0, "sweep_exempt": 0}
    for gi, g in enumerate(meta["groups"]):
        cfg = dict(g["cfg"])
        cfg["precise_facedown"] = precise
        seeds = g["seeds"]
        n = len(seeds)
        vec = be.BalatroVecEnv(n, cfg, threads=threads)
        bufs = vec.buffers()
        vec.reset_arrays(seeds)
        want_d = z[f"g{gi}_digests"]
        hand_n = z[f"g{gi}_hand_n"]
        fdr = z[f"g{gi}_fd"]
        acts = z[f"g{gi}_actions"]
        dead = np.zeros(n, dtype=bool)
        exempt = np.zeros(n, dtype=bool)
        sweep = {**SWEEP_DIVERGED.get(g["name"], {}), **REVIEW_DIVERGED.get(g["name"], {})}
        for t in range(acts.shape[0]):
            obs = {k: np.asarray(v) for k, v in P.obs_dict(bufs["obs_f"], bufs["obs_i"]).items()}
            msk = {k: np.asarray(v) for k, v in P.mask_dict(bufs["mask_b"], bufs["mask_i"]).items()}
            dead |= hand_n[t] > refkit.HAND_WINDOW_OLD
            live = ~dead & ~exempt
            got = refkit.field_digests(obs, msk)
            # the rows the old build never had are zero for a <= 8-card hand
            assert not obs["sub_play"][live][:, refkit.BASE_ROWS:].any(), (gi, t)
            for i in np.flatnonzero(live):
                if fdr[t, i] and precise:
                    skipped_fd += 1
                    diff = np.flatnonzero(got[i] != want_d[t, i])
                    if any(keys[j] not in ("sub_play", "g_pv") for j in diff)                             and seeds[i] in sweep and t >= sweep[seeds[i]]:
                        exempt[i] = True     # a table env diverges on a face-down step
                        soft["sweep_exempt"] += 1
                        continue
                    for j in diff:       # only the preview columns may differ
                        assert keys[j] in ("sub_play", "g_pv"), (gi, t, i, keys[j])
                        soft["rows_added"] += 1
                    continue
                bad = np.flatnonzero(got[i] != want_d[t, i])
                if bad.size and seeds[i] in sweep and t >= sweep[seeds[i]]:
                    exempt[i] = True
                    soft["sweep_exempt"] += 1
                    continue
                assert bad.size == 0, (f"group {g['name']} step {t} env {i} precise={precise}: "
                                       f"fields differ: {[keys[j] for j in bad]}")
                compared += 1
            a = acts[t]
            a_type = np.ascontiguousarray(a[:, 0]).copy()
            a_type[exempt] = -1
            vec.step_arrays(a_type, np.ascontiguousarray(a[:, 1]),
                            np.ascontiguousarray(a[:, 2]), np.ascontiguousarray(a[:, 4:7]),
                            np.ascontiguousarray(a[:, 3]))
    return compared, skipped_fd, soft


def test_replay_is_bit_identical_in_legacy_face_down_mode(ref):
    compared, skipped, soft = _replay(ref, precise=False)
    assert skipped == 0
    assert soft["sweep_exempt"] <= sum(len(v) for v in SWEEP_DIVERGED.values()) + sum(len(v) for v in REVIEW_DIVERGED.values())
    assert compared > 20000, compared          # (step, env) states compared field by field


def test_replay_is_bit_identical_in_default_mode_except_visible_face_down_previews(ref):
    compared, skipped, soft = _replay(ref, precise=True)
    assert compared > 18000, compared
    assert soft["sweep_exempt"] <= sum(len(v) for v in SWEEP_DIVERGED.values()) + sum(len(v) for v in REVIEW_DIVERGED.values())
    assert skipped > 500, skipped              # face-down states exist and were examined
    print(f"replay default mode: {compared} states identical, {skipped} face-down states "
          f"examined ({soft['rows_added']} field diffs, all sub_play/g_pv)")


def _policy():
    from evalkit import load_policy
    return load_policy(str(CKPT), torch.device("cpu")).eval()


@pytest.mark.skipif(not CKPT.exists(), reason="v4a checkpoint not available")
def test_v4a_checkpoint_computes_the_same_actions_and_logprobs(ref):
    z, _ = ref
    spec = be.env_spec()["PACKED"]
    obs_f = refkit.old_obs_f_to_new(z["st_obs_f"], spec)
    obs_i = refkit.old_obs_i_to_new(z["st_obs_i"], spec)
    mask_i = refkit.old_mask_i_to_new(z["st_mask_i"], spec)
    mask_b = refkit.old_mask_b_to_new(z["st_mask_b"], spec)
    pol = _policy()
    sd_keys = set(pol.state_dict())
    # no new parameters: the checkpoint's own keys are exactly the model's keys
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    ck_sd = {k.removeprefix("_orig_mod."): v for k, v in (ck["model"] if "model" in ck else ck).items()}
    assert sd_keys == set(ck_sd), (sorted(sd_keys ^ set(ck_sd))[:10])

    n = obs_f.shape[0]
    o = P.obs_dict(torch.from_numpy(obs_f), torch.from_numpy(obs_i))
    m = P.mask_dict(torch.from_numpy(mask_b), torch.from_numpy(mask_i))
    with torch.no_grad():
        gip, gfp = pol.act_packed(o, m, greedy=True)
    want_ip, want_fp = torch.from_numpy(z["st_g_ip"]), torch.from_numpy(z["st_g_fp"])
    # identical greedy actions (all columns incl. present-token count)
    bad = (gip != want_ip).any(-1)
    assert not bad.any(), f"{int(bad.sum())} of {n} greedy actions changed"
    assert torch.allclose(gfp, want_fp, atol=2e-4, rtol=1e-4), (gfp - want_fp).abs().max()
    # evaluating the recorded SAMPLED actions: same log-prob / entropy / value
    acts = PO.unpack_act(torch.from_numpy(z["st_s_ip"]), torch.zeros(n, 3))
    with torch.no_grad():
        ev = pol.evaluate(o, m, acts)
    got = torch.stack([ev["logp"], ev["entropy"], ev["value"]], -1)
    want = torch.from_numpy(z["st_s_fp"])
    assert torch.allclose(got, want, atol=2e-4, rtol=1e-4), (got - want).abs().max()
    print(f"{n} recorded states: greedy actions identical, max |dlogp,dent,dvalue| = "
          f"{max((gfp - want_fp).abs().max().item(), (got - want).abs().max().item()):.2e}")
