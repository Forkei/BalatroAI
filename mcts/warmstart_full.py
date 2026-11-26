#!/usr/bin/env python
"""Pad a FULL training checkpoint (model + Adam moments) from the 344-wide
global obs to the 359-wide one (deck one-hot), so a pre-deck run can be RESUMED
(not just warm-started) on the current engine. Same splice as warmstart_obs.py:
15 zero columns at column 344 of global_mlp.0.weight and of its two moments.

    python warmstart_full.py IN.pt OUT.pt
"""
import sys

import torch

KEY, OLD, NEW = "global_mlp.0.weight", 344, 359


def pad(t):
    z = t.new_zeros(t.shape[0], NEW - OLD)
    return torch.cat([t[:, :OLD], z, t[:, OLD:]], 1)


def main(inp, out):
    ck = torch.load(inp, map_location="cpu", weights_only=False)
    sd = ck["model"]
    names = [k for k in sd if not k.endswith(("num_batches_tracked",))]
    old_w = sd[KEY].shape[1]
    sd[KEY] = pad(sd[KEY])
    n_pad = 0
    if "optim" in ck:
        # Adam state is keyed by parameter index in policy.parameters() order,
        # which is the state_dict order for this module (no buffers persisted).
        idx = names.index(KEY)
        st = ck["optim"]["state"][idx]
        assert st["exp_avg"].shape[1] == old_w, (st["exp_avg"].shape, old_w)
        st["exp_avg"] = pad(st["exp_avg"])
        st["exp_avg_sq"] = pad(st["exp_avg_sq"])
        n_pad = 2
    torch.save(ck, out)
    print(f"{KEY}: {old_w} -> {sd[KEY].shape[1]} in_features; padded {n_pad} Adam moments; "
          f"global_step={ck.get('global_step')}; wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
