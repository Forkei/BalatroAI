#!/usr/bin/env python
"""Warm-start a checkpoint trained on the OLD global-obs layout (GLOBAL_LEN=344,
no deck one-hot) into the NEW layout (GLOBAL_LEN=359, +15-slot deck one-hot).

Only the policy net's first global layer sees the change: `global_mlp.0.weight`
is `Linear(g_in, 384)`, whose input is `cat([global(GLOBAL_LEN), deck_remaining,
deck_aux, dmod_pool, blind, blind, voucher, pack_id])` (policy.py:319-325). The
deck one-hot was APPENDED to the global block, so its 15 new columns land at
column index == OLD_GLOBAL_LEN inside that weight. We splice in 15 zero columns
there (a fresh deck one-hot contributes nothing → identical forward pass on the
Red deck) and leave every other tensor untouched. The d256 body then loads into
the new-obs net unchanged.

Usage:
    python warmstart_obs.py IN.pt OUT.pt [--old-global-len 344]
"""
import argparse
import torch

# New layout constant (be.env_spec()["G_DECK_ID"] / GLOBAL_LEN). Kept explicit
# so the shim runs without importing the freshly-built extension.
NEW_GLOBAL_LEN = 359
KEY = "global_mlp.0.weight"


def _find_state_dict(ckpt):
    """Return (container, state_dict) — container is the object we mutate in
    place so torch.save round-trips the original wrapper structure."""
    if isinstance(ckpt, dict):
        for k in ("model", "state_dict", "model_state_dict", "net"):
            if k in ckpt and isinstance(ckpt[k], dict) and KEY in ckpt[k]:
                return ckpt[k], ckpt[k]
        if KEY in ckpt:
            return ckpt, ckpt
    raise KeyError(f"could not find '{KEY}' in checkpoint")


def pad_global_weight(sd, old_global_len=344, new_global_len=NEW_GLOBAL_LEN):
    n_new = new_global_len - old_global_len
    if n_new <= 0:
        raise ValueError(f"new_global_len {new_global_len} <= old {old_global_len}")
    w = sd[KEY]  # [384, g_in_old]
    out_dim, g_in_old = w.shape
    pad = w.new_zeros(out_dim, n_new)
    # Insert the zero columns right after the old global block.
    w_new = torch.cat([w[:, :old_global_len], pad, w[:, old_global_len:]], dim=1)
    sd[KEY] = w_new
    return g_in_old, w_new.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--old-global-len", type=int, default=344)
    ap.add_argument("--new-global-len", type=int, default=NEW_GLOBAL_LEN)
    args = ap.parse_args()

    ckpt = torch.load(args.inp, map_location="cpu", weights_only=False)
    _, sd = _find_state_dict(ckpt)
    old_in, new_in = pad_global_weight(sd, args.old_global_len, args.new_global_len)
    torch.save(ckpt, args.out)
    print(f"{KEY}: {old_in} -> {new_in} in_features "
          f"(+{args.new_global_len - args.old_global_len} zero cols at "
          f"col {args.old_global_len}); wrote {args.out}")


if __name__ == "__main__":
    main()
