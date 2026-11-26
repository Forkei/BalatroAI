"""Zero-training diagnostic: a v3 checkpoint + a fixed preview prior on the play/discard logits.

    python prior_sweep.py CKPT N_SEEDS OUT_DIR 0,64,512 [discard_scale]


The v4 branches are zero-init, so a v4 net with run6c weights is exactly run6c.
Setting only the two preview skip weights (pv_prior) biases play selection
toward the highest previewed score (and discards toward keeping the best play).
If the win rate moves, the net's in-round choices leave score on the table.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit  # noqa: E402
from policy import BalatroPolicy, PD_KEPT_DELTA, PP_DELTA_BEST  # noqa: E402

ckpt = sys.argv[1]
n = int(sys.argv[2])
out_dir = Path(sys.argv[3])
priors = [float(x) for x in sys.argv[4].split(",")]
disc_scale = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
dev = torch.device("cuda")
ck = torch.load(ckpt, map_location=dev, weights_only=False)
sd = ck["model"]
arch = dict(d_model=sd["out_norm.bias"].shape[0], d_ff=sd["encoder.layers.0.linear1.weight"].shape[0],
            d_trunk=sd["trunk.0.weight"].shape[0],
            n_layers=len([k for k in sd if k.endswith(".self_attn.in_proj_weight")]), n_heads=8)
seeds = evalkit.panel_seeds("SOLVE", n)
base = None
for p in priors:
    pol = BalatroPolicy(obs_v4=True, **arch).to(dev)
    missing, unexpected = pol.load_state_dict(sd, strict=False)
    assert not unexpected
    with torch.no_grad():
        pol.pv_play_skip.weight[0, PP_DELTA_BEST] = p
        pol.pv_disc_skip.weight[0, PD_KEPT_DELTA] = p * disc_scale
    rows, st = evalkit.run_panel(pol, seeds, device=dev, stake=1, unlock="random", greedy=True,
                                 guard_moves=-1, threads=4, env_extra={"obs_version": 4})
    s = evalkit.summarize(rows)
    evalkit.write_rows(rows, out_dir / f"run6c_prior{p:g}_d{disc_scale:g}_SOLVE{n}.csv")
    line = (f"prior {p:5.1f} (discard x{disc_scale:g}): win {s['win']:.4f} +/- {s['win_ci95']:.4f}  ante {s['mean_ante']:.3f}  "
            f"steps/game {s['mean_steps']:.0f}  trunc {s['truncated']}  death-ante {s['death_ante']}")
    if base is None:
        base = rows
    else:
        c = evalkit.paired(base, rows)
        line += (f"\n      paired vs prior {priors[0]:g}: d_win {c['d_win']:+.4f} +/- {c['d_win_ci95']:.4f}  "
                 f"d_ante {c['d_ante']:+.3f} +/- {c['d_ante_ci95']:.3f}  flips +{c['a_loss_b_win']}/-{c['a_win_b_loss']}")
    print(line, flush=True)
