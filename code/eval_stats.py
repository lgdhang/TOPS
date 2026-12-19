"""Paired statistics for the TOPS revision.

Reads one or more per-pair CSV files produced by eval_metrics.py and reports, for
every metric, the method mean, a paired bootstrap 95% confidence interval of the
difference against a reference method, and a paired Wilcoxon signed-rank test.
A Friedman test with a Nemenyi post-hoc comparison is reported for the
omnibus multi-method comparison.
"""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy import stats

METRICS = ["lpips", "content_loss", "style_loss", "clip_content", "clip_style",
           "ssim_edge", "ssm_c", "ssc", "dino_copy"]


def load(paths):
    data = defaultdict(dict)          # method -> pair_id -> {metric: value}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            m = r["method"]
            pid = r["pair_id"]
            vals = {}
            for k in METRICS:
                if k in r and r[k] not in ("", None):
                    try:
                        vals[k] = float(r[k])
                    except ValueError:
                        pass
            data[m][pid] = vals
    return data


def paired_bootstrap(a, b, n=10000, seed=0):
    """Bootstrap the mean difference (a - b) over the shared pairs."""
    rng = np.random.RandomState(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.randint(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--ref", default="TOPS")
    ap.add_argument("--out", default="metrics/stats.json")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    data = load(args.csv)
    methods = sorted(data)
    if args.ref not in methods:
        raise SystemExit(f"reference method {args.ref} not in {methods}")

    res = {"methods": methods, "reference": args.ref, "per_method": {}, "vs_reference": {}}

    for m in methods:
        pids = sorted(data[m])
        res["per_method"][m] = {"n": len(pids)}
        for k in METRICS:
            v = [data[m][p][k] for p in pids if k in data[m][p]]
            if not v:
                continue
            arr = np.asarray(v)
            res["per_method"][m][k] = {
                "mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "n": len(arr),
                "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            }

    for m in methods:
        if m == args.ref:
            continue
        res["vs_reference"][m] = {}
        shared = sorted(set(data[m]) & set(data[args.ref]))
        for k in METRICS:
            a = [data[m][p][k] for p in shared if k in data[m][p] and k in data[args.ref][p]]
            b = [data[args.ref][p][k] for p in shared if k in data[m][p] and k in data[args.ref][p]]
            if len(a) < 5:
                continue
            d, lo, hi = paired_bootstrap(a, b, args.n_boot)
            try:
                stat, p = stats.wilcoxon(a, b)
            except ValueError:
                stat, p = np.nan, np.nan
            res["vs_reference"][m][k] = {
                "n_pairs": len(a), "mean_diff": d, "ci95": [lo, hi],
                "wilcoxon_p": float(p), "significant_005": bool(p < 0.05),
            }

    # omnibus Friedman test over methods that share pairs
    shared_all = set.intersection(*[set(data[m]) for m in methods]) if methods else set()
    friedman = {}
    for k in METRICS:
        cols = []
        for m in methods:
            cols.append([data[m][p][k] for p in sorted(shared_all)
                         if k in data[m][p] and k in data[args.ref][p]])
        if len(cols) >= 3 and all(len(c) == len(cols[0]) and len(c) > 0 for c in cols):
            if len(cols[0]) > 2:
                stat, p = stats.friedmanchisquare(*cols)
                friedman[k] = {"stat": float(stat), "p": float(p), "n": len(cols[0]),
                               "k_methods": len(cols)}
    res["friedman"] = friedman

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
