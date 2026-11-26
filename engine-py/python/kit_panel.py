"""Item audit: how much does a start kit change what a checkpoint achieves?

For one checkpoint, stake and panel: run the PLAIN baseline once, then one run
per item with an explicit one-item start kit (`start_kit` env config, see
engine-py/README.md), paired by seed, and write one CSV row per item:

    key, name, set, tier, rarity, cost, kit, n, win_base, win, d_win, d_win_ci95,
    d_ante, d_ante_ci95, d_blinds, d_blinds_ci95, ante_shift, d_ante_adj, ...

An item that gives no gain is one the net cannot use (or that is not worth
having). Items: every joker, every tier-1 voucher, every tier-2 voucher together
with its tier-1 (the kit lists both). Intervals are 95% normal intervals of the
paired mean difference (`evalkit.paired`). `ante_shift` is the ante bookkeeping
the kit itself causes (Hieroglyph / Petroglyph lower the ante by one each at the
start), so `d_ante_adj = d_ante - ante_shift`, and each such step adds three cheap
blinds to the count (`d_blinds_adj = d_blinds + 3 * ante_shift`). `d_blinds`
(blinds cleared) is the number to read when wins are rare (Gold).

Resumable: one rows file per item under `<out-dir>/rows/`; an item with a file is
skipped, so a killed run continues where it stopped (`--rerun KEY,..` forces
items again). GPU-capped (`--vram-fraction`, default 0.2), below-normal
priority, env threads <= 4 by default.

Examples
    python kit_panel.py --ckpt model_300M.pt --stake 1 --n 200 --out-dir bench/s1 \\
        --env-json '{"obs_version": 4, "auto_order": true}' --guard-moves -1
    python kit_panel.py ... --items j_baron,v_hone          # a subset (tier-2 brings its tier-1)
    python kit_panel.py ... --items jokers                  # a group: jokers | vouchers | tier1 | tier2 | all
    python kit_panel.py ... --kit-json '{"jokers": ["j_baron", "j_mime"]}' --label baron_mime
    python kit_panel.py ... --summarize-only                # rebuild panel.csv from the rows files
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balatro_env as be  # noqa: E402
import evalkit  # noqa: E402

# ante bookkeeping of the vouchers that move the ante at the start
ANTE_SHIFT = {"v_hieroglyph": -1, "v_petroglyph": -1}

COLUMNS = ["key", "name", "set", "tier", "rarity", "cost", "kit", "n", "sold_first", "held_b1", "win_base", "win", "d_win",
           "d_win_ci95", "ante_base", "ante", "d_ante", "d_ante_ci95", "blinds_base", "blinds",
           "d_blinds", "d_blinds_ci95", "ante_shift", "d_ante_adj", "d_blinds_adj", "flips_up",
           "flips_down", "truncated", "cash_control", "d_win_vs_cash", "d_win_vs_cash_ci95",
           "d_ante_vs_cash", "d_ante_vs_cash_ci95", "d_blinds_vs_cash", "d_blinds_vs_cash_ci95",
           "cash_mode", "d_win_vs_rawcash", "d_win_vs_rawcash_ci95", "d_ante_vs_rawcash",
           "d_ante_vs_rawcash_ci95", "d_blinds_vs_rawcash", "d_blinds_vs_rawcash_ci95"]

# A joker the net sells at its first action is worth its sell value in cash and nothing else
# (max(1, cost // 2), card.lua:382). `cash_<k>` kits ({"dollars": k}) are the control that tells
# that apart from the joker's own effect: the same paired seeds, the same money, no joker.
CASH_CONTROLS = range(1, 11)


def catalog() -> dict[str, dict]:
    """key -> facts, from the engine (rarity / cost / the tier-1 a voucher requires)."""
    out: dict[str, dict] = {}
    for sec, rows in be.kit_items().items():
        for r in rows:
            out[r["key"]] = dict(r, section=sec)
    return out


def item_kit(key: str, cat: dict[str, dict]) -> dict:
    """The explicit one-item kit of a catalog key (a tier-2 voucher with its tier-1)."""
    c = cat[key]
    if c["section"] == "jokers":
        return {"jokers": [key]}
    if c["section"] == "vouchers":
        return {"vouchers": ([c["requires"]] if c["requires"] else []) + [key]}
    return {"consumables": [key]}


def select_items(spec: str, cat: dict[str, dict]) -> list[str]:
    groups = {
        "jokers": [k for k, c in cat.items() if c["section"] == "jokers"],
        "tier1": [k for k, c in cat.items() if c["section"] == "vouchers" and not c["requires"]],
        "tier2": [k for k, c in cat.items() if c["section"] == "vouchers" and c["requires"]],
        "consumables": [k for k, c in cat.items() if c["section"] == "consumables"],
    }
    groups["vouchers"] = groups["tier1"] + groups["tier2"]
    groups["all"] = groups["jokers"] + groups["vouchers"]
    out: list[str] = []
    if spec.strip().lower() == "none":
        return out
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        if tok in groups:
            out += groups[tok]
        elif tok in cat:
            out.append(tok)
        else:
            raise SystemExit(f"unknown item or group {tok!r}")
    seen: set[str] = set()
    return [k for k in out if not (k in seen or seen.add(k))]


def run_rows(policy, seeds, args, device, env_extra: dict, kit: dict | None, track_joker: str = ""):
    extra = dict(env_extra)
    if kit is not None:
        extra["start_kit"] = kit
    jid = be.catalog_id(track_joker) if track_joker else 0
    rows, _ = evalkit.run_panel(
        policy, seeds, device=device, stake=args.stake, unlock=args.unlock,
        deck=args.deck or None, greedy=not args.sample, guard_moves=args.guard_moves,
        amp_dtype=None if args.amp == "off" else __import__("torch").bfloat16,
        threads=args.threads, chunk=args.chunk, env_extra=extra or None,
        track_joker_id=jid, protect_joker_id=jid if args.protect_kit else 0)
    return rows


def summarize_item(key: str, kit: dict, cat: dict, base_rows: list[dict], rows: list[dict],
                   label_name: str | None = None) -> dict:
    p = evalkit.paired(base_rows, rows)
    sb, sk = evalkit.summarize(base_rows), evalkit.summarize(rows)
    c = cat.get(key, {})
    shift = sum(ANTE_SHIFT.get(v, 0) for v in kit.get("vouchers", []))
    # what became of a kit joker: sold at the very first action / still owned when the
    # first blind was cleared (blank for vouchers: they cannot be sold)
    sold_first = held_b1 = ""
    if rows and "kit_gone_step" in rows[0]:
        sold_first = round(float(np.mean([r["kit_gone_step"] == 1 for r in rows])), 4)
        cleared = [r["kit_held_b1"] for r in rows if r["kit_held_b1"] >= 0]
        held_b1 = round(float(np.mean(cleared)), 4) if cleared else ""
    return dict(sold_first=sold_first, held_b1=held_b1,
        key=key, name=label_name or c.get("name", key), set=c.get("set", "kit"),
        tier=(2 if c.get("requires") else 1) if c.get("section") == "vouchers" else "",
        rarity=c.get("rarity", ""), cost=c.get("cost", ""), kit=json.dumps(kit, separators=(",", ":")),
        n=p["n"], win_base=round(sb["win"], 4), win=round(sk["win"], 4),
        d_win=round(p["d_win"], 4), d_win_ci95=round(p["d_win_ci95"], 4),
        ante_base=round(sb["mean_ante"], 4), ante=round(sk["mean_ante"], 4),
        d_ante=round(p["d_ante"], 4), d_ante_ci95=round(p["d_ante_ci95"], 4),
        blinds_base=round(sb["mean_blinds"], 4), blinds=round(sk["mean_blinds"], 4),
        d_blinds=round(p["d_blinds"], 4), d_blinds_ci95=round(p["d_blinds_ci95"], 4),
        ante_shift=shift, d_ante_adj=round(p["d_ante"] - shift, 4),
        d_blinds_adj=round(p["d_blinds"] + 3 * shift, 4),
        flips_up=p["a_loss_b_win"], flips_down=p["a_win_b_loss"], truncated=sk["truncated"])


def line_fit(ks, means, ses):
    """Least-squares line through the cash controls (dollars k -> gain over the plain
    baseline). Returns `predict(k) -> (value, se)`; the se of the prediction uses the
    larger of the controls' own sampling variance and the scatter around the line.

    One control run is a single noisy sample of "what k dollars buy" (at White the ten
    controls are not even monotone: +0.035, +0.015, +0.050 ...), so a joker compared
    with the raw control of ITS sell value inherits that noise (it made a spurious
    rank correlation of -0.44 with the joker's cost). The line pools the ten."""
    ks, y = np.asarray(ks, dtype=float), np.asarray(means, dtype=float)
    kb = ks.mean()
    sxx = float(((ks - kb) ** 2).sum())
    b = float(((ks - kb) * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - b * kb)
    resid = y - (a + b * ks)
    s2 = max(float(np.mean(np.asarray(ses, dtype=float) ** 2)),
             float((resid ** 2).sum() / max(1, len(ks) - 2)))

    def predict(k: float) -> tuple[float, float]:
        return a + b * k, float((s2 * (1.0 / len(ks) + (k - kb) ** 2 / sxx)) ** 0.5)

    return predict


METRICS = (("d_win", "d_win_ci95"), ("d_ante", "d_ante_ci95"), ("d_blinds", "d_blinds_ci95"))


def write_panel(out_dir: Path, cat: dict, base_rows: list[dict]) -> list[dict]:
    """Rebuild panel.csv from every rows file present (the source of truth)."""
    table = []
    controls: dict[int, list[dict]] = {}
    items = []
    for f in sorted((out_dir / "rows").glob("*.csv")):
        meta = out_dir / "rows" / (f.stem + ".kit.json")
        kit = json.loads(meta.read_text()) if meta.exists() else None
        if kit is None:
            continue
        rows = evalkit.read_rows(f)
        if f.stem.startswith("cash_") and f.stem[5:].isdigit():
            controls[int(f.stem[5:])] = rows
            continue
        items.append((f.stem, kit, rows))
    for key, kit, rows in items:
        r = summarize_item(key, kit, cat, base_rows, rows, label_name=kit.get("_label"))
        sv = max(1, int(cat.get(key, {}).get("cost", 0) or 0) // 2)
        if cat.get(key, {}).get("section") == "jokers" and sv in controls:
            pc = evalkit.paired(controls[sv], rows)
            raw = dict(d_win_vs_rawcash=pc["d_win"], d_win_vs_rawcash_ci95=pc["d_win_ci95"],
                       d_ante_vs_rawcash=pc["d_ante"], d_ante_vs_rawcash_ci95=pc["d_ante_ci95"],
                       d_blinds_vs_rawcash=pc["d_blinds"], d_blinds_vs_rawcash_ci95=pc["d_blinds_ci95"])
            r.update(cash_control=f"cash_{sv}", **{k: round(v, 4) for k, v in raw.items()})
            if len(controls) >= 3:
                # headline: the item against the LINE through all cash controls at its
                # sell value (the se adds the item's and the line's; the covariance of the
                # two paired differences is ignored, which only makes the interval wider)
                ks = sorted(controls)
                cps = {k: evalkit.paired(base_rows, controls[k]) for k in ks}
                r["cash_mode"] = "fit"
                for m, mci in METRICS:
                    pred = line_fit(ks, [cps[k][m] for k in ks], [cps[k][mci] / 1.96 for k in ks])
                    val, se_fit = pred(sv)
                    r[m + "_vs_cash"] = round(r[m] - val, 4)
                    r[mci.replace("_ci95", "") + "_vs_cash_ci95"] = round(
                        1.96 * ((r[mci] / 1.96) ** 2 + se_fit ** 2) ** 0.5, 4)
            else:
                r["cash_mode"] = "raw"
                r.update(d_win_vs_cash=r["d_win_vs_rawcash"], d_win_vs_cash_ci95=r["d_win_vs_rawcash_ci95"],
                         d_ante_vs_cash=r["d_ante_vs_rawcash"], d_ante_vs_cash_ci95=r["d_ante_vs_rawcash_ci95"],
                         d_blinds_vs_cash=r["d_blinds_vs_rawcash"],
                         d_blinds_vs_cash_ci95=r["d_blinds_vs_rawcash_ci95"])
        table.append(r)
    if controls:
        with open(out_dir / "cash_controls.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["control", "dollars", "n", "win", "d_win", "d_win_ci95", "d_ante", "d_ante_ci95",
                        "d_blinds", "d_blinds_ci95"])
            for k in sorted(controls):
                pc, sk = evalkit.paired(base_rows, controls[k]), evalkit.summarize(controls[k])
                w.writerow([f"cash_{k}", k, pc["n"], round(sk["win"], 4), round(pc["d_win"], 4),
                            round(pc["d_win_ci95"], 4), round(pc["d_ante"], 4), round(pc["d_ante_ci95"], 4),
                            round(pc["d_blinds"], 4), round(pc["d_blinds_ci95"], 4)])
    for r in table:
        r["kit"] = json.dumps({k: v for k, v in json.loads(r["kit"]).items() if k != "_label"},
                              separators=(",", ":"))
    with open(out_dir / "panel.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(table, key=lambda r: -r["d_blinds"]))
    return table


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b) -> tuple[float, int, float]:
    """(rho, n, two-sided p from the t approximation)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 4 or a.std() == 0 or b.std() == 0:
        return float("nan"), n, float("nan")
    ra, rb = _rank(a), _rank(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    t = rho * np.sqrt((n - 2) / max(1e-12, 1 - rho ** 2))
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))      # normal approximation of the t tail
    return rho, n, float(p)


def report(panel_csv: Path, metric: str, top: int = 20) -> str:
    """Markdown summary of one panel.csv: the items with the largest and the
    smallest gain on `metric` (a column of the table, default d_win / d_blinds_adj
    by stake), every item whose gain is indistinguishable from zero or negative,
    and the rank correlation of the gain with cost and rarity."""
    rows = list(csv.DictReader(open(panel_csv, newline="")))
    f = lambda r, k: float(r[k]) if r[k] not in ("", None) else float("nan")  # noqa: E731
    rows = [r for r in rows if np.isfinite(f(r, metric))]       # (the *_vs_cash metrics exist for jokers only)
    ci = metric + "_ci95" if metric + "_ci95" in rows[0] else None
    if metric == "d_blinds_adj":
        ci = "d_blinds_ci95"
    if metric == "d_ante_adj":
        ci = "d_ante_ci95"
    if metric.endswith("_vs_cash"):
        ci = metric + "_ci95"
    rows.sort(key=lambda r: -f(r, metric))
    n = int(rows[0]["n"])

    def line(r):
        g, c = f(r, metric), f(r, ci)
        return (f"| {r['key']} | {r['name']} | {r['set'] if r['set'] != 'Joker' else 'joker r' + r['rarity']} | "
                f"{r['cost']} | {g:+.3f} +/- {c:.3f} | {f(r, 'd_win'):+.3f} +/- {f(r, 'd_win_ci95'):.3f} | "
                f"{f(r, 'd_blinds'):+.2f} +/- {f(r, 'd_blinds_ci95'):.2f} | {f(r, 'd_ante'):+.2f} |")

    head = ("| key | name | kind | cost | " + metric + " +/- 95% | d_win | d_blinds | d_ante |\n"
            "|---|---|---|---|---|---|---|---|")
    out = [f"Panel {panel_csv} ({len(rows)} items, n = {n} paired seeds per item; baseline win "
           f"{f(rows[0], 'win_base'):.3f}, ante {f(rows[0], 'ante_base'):.2f}, blinds "
           f"{f(rows[0], 'blinds_base'):.2f}); gain metric: {metric}.", ""]
    out += [f"Largest {top} gains:", "", head] + [line(r) for r in rows[:top]]
    out += ["", f"Smallest {top} gains:", "", head] + [line(r) for r in rows[::-1][:top]]
    zero = [r for r in rows if abs(f(r, metric)) <= f(r, ci)]
    neg = [r for r in rows if f(r, metric) < 0]
    sig_neg = [r for r in rows if f(r, metric) + f(r, ci) < 0]
    out += ["", f"Indistinguishable from zero (|gain| <= 95% half-width): {len(zero)} of {len(rows)}; "
            f"negative point estimate: {len(neg)}; significantly negative: {len(sig_neg)}.", "",
            "Negative point estimates:", "", head] + [line(r) for r in sorted(neg, key=lambda r: f(r, metric))]
    out += ["", "Indistinguishable from zero:", "", head] + [line(r) for r in zero]
    jk = [r for r in rows if r["set"] == "Joker"]
    vo = [r for r in rows if r["set"] == "Voucher"]
    out += ["", "Rank correlation of the gain (Spearman rho, n, p):", ""]
    for name, rr, col in (("jokers: cost", jk, "cost"), ("jokers: rarity", jk, "rarity"),
                          ("vouchers: cost", vo, "cost"), ("all items: cost", rows, "cost")):
        rho, m, p = spearman([f(r, metric) for r in rr], [f(r, col) for r in rr])
        out.append(f"* {name}: rho {rho:+.3f} (n {m}, p {p:.3f})")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default="", help="print a markdown report of this panel.csv and exit")
    ap.add_argument("--metric", default="d_win", help="gain column for --report")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--stake", type=int, default=1)
    ap.add_argument("--panel", default="SOLVE", choices=list(evalkit.PANELS))
    ap.add_argument("--n", type=int, default=200, help="seeds per item (and in the baseline)")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--unlock", default="random")
    ap.add_argument("--deck", default="")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of greedy")
    ap.add_argument("--guard-moves", type=int, default=-1, help="-1 = no guard")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=256, help="envs per vec env (lanes; <= 512)")
    ap.add_argument("--amp", default="bf16", choices=["off", "bf16"])
    ap.add_argument("--env-json", default='{"obs_version": 4}', help="env config (the kit is added)")
    ap.add_argument("--vram-fraction", type=float, default=0.2)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--items", default="all",
                    help="comma list of item keys and/or groups jokers|vouchers|tier1|tier2|consumables|all")
    ap.add_argument("--kit-json", default="", help="one arbitrary kit instead of --items (needs --label)")
    ap.add_argument("--label", default="", help="name / file stem of the --kit-json kit")
    ap.add_argument("--rerun", default="", help="comma list of item keys to run again")
    ap.add_argument("--cash-controls", action="store_true",
                    help="also run the money-only kits cash_1..cash_10 (the control for a joker the net sells "
                         "at once: adds the *_vs_cash columns)")
    ap.add_argument("--protect-kit", action="store_true",
                    help="eval-time rule: the kit joker can never be sold (the 'kept' variant of the audit; "
                         "without it a net that never saw a start joker may sell it at its first action)")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many NEW items (0 = all)")
    args = ap.parse_args()
    if args.report:
        print(report(Path(args.report), args.metric))
        return 0
    if not args.out_dir:
        raise SystemExit("--out-dir is required")
    args.chunk = min(args.chunk, 512)
    args.threads = min(args.threads, 4)

    out_dir = Path(args.out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)
    cat = catalog()
    def _json_arg(s: str):            # '@file.json' reads a file (shell quoting of JSON is miserable)
        return json.loads(Path(s[1:]).read_text()) if s.startswith("@") else json.loads(s)

    env_extra = _json_arg(args.env_json)
    if "start_kit" in env_extra:
        raise SystemExit("--env-json must not hold start_kit (the panel sets it per item)")
    seeds = evalkit.panel_seeds(args.panel, args.n, args.first)
    base_path = out_dir / "baseline.csv"

    if args.kit_json:
        if not args.label:
            raise SystemExit("--kit-json needs --label")
        todo = [(args.label, _json_arg(args.kit_json))]
    else:
        todo = [(k, item_kit(k, cat)) for k in select_items(args.items, cat)]
    if args.cash_controls:
        todo += [(f"cash_{k}", {"dollars": k}) for k in CASH_CONTROLS]
    rerun = {x for x in args.rerun.split(",") if x}
    for k in rerun:
        for suffix in (".csv", ".kit.json"):
            (out_dir / "rows" / (k + suffix)).unlink(missing_ok=True)

    if not args.summarize_only:
        if not args.ckpt:
            raise SystemExit("--ckpt is required")
        import torch
        from resguard import lower_priority
        lower_priority()
        device = torch.device("cuda")
        if args.vram_fraction:
            torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
        policy = evalkit.load_policy(args.ckpt, device)
        meta = dict(ckpt=str(args.ckpt), stake=args.stake, panel=args.panel, n=args.n, first=args.first,
                    unlock=args.unlock, deck=args.deck, greedy=not args.sample, guard_moves=args.guard_moves,
                    env=env_extra, protect_kit=args.protect_kit, started=time.strftime("%Y-%m-%d %H:%M:%S"))
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        t0 = time.time()
        if not base_path.exists():
            base = run_rows(policy, seeds, args, device, env_extra, None)
            evalkit.write_rows(base, base_path)
            s = evalkit.summarize(base)
            print(f"baseline: win {s['win']:.4f} ante {s['mean_ante']:.3f} blinds {s['mean_blinds']:.2f} "
                  f"trunc {s['truncated']} ({time.time() - t0:.0f}s)", flush=True)
        done = 0
        for key, kit in todo:
            if (out_dir / "rows" / f"{key}.csv").exists():
                continue
            if args.limit and done >= args.limit:
                break
            t1 = time.time()
            tj = key if cat.get(key, {}).get("section") == "jokers" else ""
            rows = run_rows(policy, seeds, args, device, env_extra, kit, track_joker=tj)
            (out_dir / "rows" / f"{key}.kit.json").write_text(json.dumps(dict(kit, _label=args.label or None)))
            evalkit.write_rows(rows, out_dir / "rows" / f"{key}.csv")   # last: its presence = done
            base_rows = evalkit.read_rows(base_path)
            r = summarize_item(key, kit, cat, base_rows, rows, label_name=args.label or None)
            done += 1
            print(f"[{done}/{len(todo)}] {key:24s} d_win {r['d_win']:+.3f}+/-{r['d_win_ci95']:.3f} "
                  f"d_blinds {r['d_blinds']:+.2f}+/-{r['d_blinds_ci95']:.2f} d_ante {r['d_ante']:+.2f} "
                  f"({time.time() - t1:.0f}s)", flush=True)
    if base_path.exists():
        table = write_panel(out_dir, cat, evalkit.read_rows(base_path))
        print(f"panel.csv: {len(table)} items -> {out_dir / 'panel.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
