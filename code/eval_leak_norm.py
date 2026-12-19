"""Normalized layout sensitivity.

LS = LPIPS(result with the original reference, result with a patch-permuted reference)
measures how much a result changes when the arrangement of the reference is destroyed
while its patch multiset is kept.  A method with a strong style signal changes more for
*any* change of the reference, so LS alone cannot separate "the arrangement of the
reference leaks into the result" from "the result follows the reference".

We therefore also measure the style floor of a method: for a fixed content image, the
mean LPIPS between the results obtained with two *different* references.  The ratio
LS / floor is the fraction of the reference-induced variation of the result that a pure
rearrangement of the reference produces.  A method that only transfers local texture
statistics has a ratio close to zero; a method whose result follows the arrangement of
the reference has a ratio close to one.

    python eval_leak_norm.py --pairs pairs_leak50_orig.csv --out_dir out/main/ours \
        --ls_csv metrics/leak50_ours.csv --method ours --json_out metrics/leaknorm_ours.json
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch

from eval_metrics import DEVICE, TFM, Backbones, find_out, load_pil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ls_csv", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--art_ckpt", required=True)
    ap.add_argument("--json_out", required=True)
    ap.add_argument("--csv_out", default="")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8")))
    bb = Backbones(args.art_ckpt)

    # ---- style floor: same content, two different references -------------------
    by_content = defaultdict(list)
    for r in rows:
        p = find_out(args.out_dir, r["pair_id"])
        if p is not None:
            by_content[os.path.basename(r["content"])].append((r["pair_id"], p))

    floor_pairs = []          # (content, pair_id_i, pair_id_j, lpips)
    floor_by_content = {}
    for cname, items in by_content.items():
        imgs = [(pid, TFM(load_pil(p)).unsqueeze(0).to(DEVICE)) for pid, p in items]
        vals = []
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                with torch.no_grad():
                    v = float(bb.lpips(imgs[i][1], imgs[j][1]).item())
                vals.append(v)
                floor_pairs.append((cname, imgs[i][0], imgs[j][0], v))
        if vals:
            floor_by_content[cname] = float(np.mean(vals))

    floor_all = float(np.mean([v for _, _, _, v in floor_pairs])) if floor_pairs else float("nan")

    # ---- layout sensitivity per pair (mean over the permutations) --------------
    ls_rows = list(csv.DictReader(open(args.ls_csv, encoding="utf-8")))
    per_pair = defaultdict(list)
    for r in ls_rows:
        per_pair[r["pair_id"]].append(float(r["ls_lpips"]))
    ls_pair = {pid: float(np.mean(v)) for pid, v in per_pair.items()}

    content_of = {r["pair_id"]: os.path.basename(r["content"]) for r in rows}

    pairs = []                # (pair_id, ls, floor_of_content, ratio)
    for pid, ls in ls_pair.items():
        c = content_of.get(pid)
        if c is None or c not in floor_by_content:
            continue
        f = floor_by_content[c]
        pairs.append((pid, ls, f, ls / f if f > 0 else float("nan")))

    ls_mean = float(np.mean([p[1] for p in pairs])) if pairs else float("nan")
    ratio_mean = float(np.mean([p[3] for p in pairs])) if pairs else float("nan")

    # ---- bootstrap over pairs (the unit of resampling is the content--style pair)
    rng = np.random.default_rng(0)
    n = len(pairs)
    boot_ls, boot_ratio, boot_floor = [], [], []
    if n > 1:
        arr = np.array([[p[1], p[2], p[3]] for p in pairs])
        for _ in range(args.n_boot):
            idx = rng.integers(0, n, n)
            s = arr[idx]
            boot_ls.append(float(s[:, 0].mean()))
            boot_floor.append(float(s[:, 1].mean()))
            boot_ratio.append(float(s[:, 2].mean()))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2

    out = {
        "method": args.method,
        "n_pairs": n,
        "ls_lpips_mean": ls_mean,
        "ls_lpips_ci95": ci(boot_ls),
        "style_floor_mean": floor_all,
        "style_floor_ci95": ci(boot_floor),
        "ratio_mean": ratio_mean,
        "ratio_ci95": ci(boot_ratio),
        "ratio_of_means": ls_mean / floor_all if floor_all == floor_all and floor_all > 0 else float("nan"),
        "n_floor_pairs": len(floor_pairs),
    }
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    json.dump(out, open(args.json_out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))

    if args.csv_out:
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["method", "pair_id", "ls_lpips", "style_floor", "ratio"])
            for pid, ls, fl, ra in pairs:
                w.writerow([args.method, pid, f"{ls:.6f}", f"{fl:.6f}", f"{ra:.6f}"])


if __name__ == "__main__":
    main()
