"""Paired bootstrap on the normalized layout sensitivity.

The per-pair files written by eval_leak_norm.py contain, for every content--style
pair, the layout sensitivity LS, the style floor SF of the content image and their
ratio.  Two methods evaluated on the same pairs can therefore be compared with a
paired bootstrap: the pair is the unit of resampling and the same resample is used
for both methods, so the interval of the difference is the interval of the paired
comparison.

    python eval_leaknorm_paired.py --metrics metrics --out metrics/leaknorm_paired.json
"""

import argparse
import csv
import json
import os

import numpy as np

PAIRS = [("ours", "noquant"), ("ours", "diffusest"), ("noquant", "diffusest"),
         ("ours", "zstar"), ("noquant", "zstar"), ("ours", "styleid"),
         ("noquant", "styleid"), ("ours", "budget_random"), ("ours", "budget_pool"),
         ("noquant", "budget_pool"), ("layers_low", "layers_high"),
         ("layers_low", "layers_mid"), ("layers_mid", "layers_high"),
         ("ours", "no_rgsa"), ("noquant", "noquant_no_rgsa")]


def load(metrics, stem):
    path = os.path.join(metrics, "leaknorm_%s.csv" % stem)
    if not os.path.exists(path):
        return None
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[r["pair_id"]] = (float(r["ls_lpips"]), float(r["style_floor"]),
                             float(r["ratio"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics")
    ap.add_argument("--out", default="metrics/leaknorm_paired.json")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    res = {}
    for a, b in PAIRS:
        A, B = load(args.metrics, a), load(args.metrics, b)
        if not A or not B:
            print("[skip] %s vs %s (missing file)" % (a, b))
            continue
        ids = sorted(set(A) & set(B))
        if len(ids) < 5:
            print("[skip] %s vs %s (only %d shared pairs)" % (a, b, len(ids)))
            continue
        arr = np.array([[A[i][0], B[i][0], A[i][2], B[i][2]] for i in ids])
        n = len(ids)
        rng = np.random.default_rng(0)
        d_ls, d_ratio = [], []
        for _ in range(args.n_boot):
            idx = rng.integers(0, n, n)
            s = arr[idx]
            d_ls.append(float((s[:, 0] - s[:, 1]).mean()))
            d_ratio.append(float((s[:, 2] - s[:, 3]).mean()))
        d_ls = np.array(d_ls)
        d_ratio = np.array(d_ratio)
        mean_ls = float((arr[:, 0] - arr[:, 1]).mean())
        mean_ratio = float((arr[:, 2] - arr[:, 3]).mean())
        p_ls = float(2 * min((d_ls <= 0).mean(), (d_ls >= 0).mean()))
        p_ratio = float(2 * min((d_ratio <= 0).mean(), (d_ratio >= 0).mean()))
        res["%s_vs_%s" % (a, b)] = {
            "a": a, "b": b, "n": n,
            "ls_a": float(arr[:, 0].mean()), "ls_b": float(arr[:, 1].mean()),
            "ls_diff": mean_ls,
            "ls_ci95": [float(np.percentile(d_ls, 2.5)), float(np.percentile(d_ls, 97.5))],
            "ls_p": p_ls,
            "ratio_a": float(arr[:, 2].mean()), "ratio_b": float(arr[:, 3].mean()),
            "ratio_diff": mean_ratio,
            "ratio_ci95": [float(np.percentile(d_ratio, 2.5)),
                           float(np.percentile(d_ratio, 97.5))],
            "ratio_p": p_ratio,
        }
        print("%-28s LS %+.4f [%+.4f, %+.4f] p=%.4f | ratio %+.4f [%+.4f, %+.4f] p=%.4f"
              % (a + " - " + b, mean_ls, res["%s_vs_%s" % (a, b)]["ls_ci95"][0],
                 res["%s_vs_%s" % (a, b)]["ls_ci95"][1], p_ls,
                 mean_ratio, res["%s_vs_%s" % (a, b)]["ratio_ci95"][0],
                 res["%s_vs_%s" % (a, b)]["ratio_ci95"][1], p_ratio))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=2)
    print("[ok] wrote", args.out)


if __name__ == "__main__":
    main()
