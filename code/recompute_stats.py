# -*- coding: utf-8 -*-
"""Recompute the paired statistics of Table 4 for the recommended configuration.

collect_results.py builds the table with the prototype path as the reference
(main_ours).  After the method rewrite the reference is the hard-injection path
(main_ours_noquant), so the same computation is repeated with that reference.
The Friedman omnibus test does not depend on the reference and is reproduced
only to confirm that it is unchanged.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

MET = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "metrics")
BASELINES = [("gatys", "Gatys"), ("diffusest", "DiffuseST"),
             ("styleid", "StyleID"), ("zstar", "Z*")]
KEYS = ("lpips", "ssm_c", "ssc")


def load_csv(tag):
    rows = []
    with open(os.path.join(MET, tag + ".csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def bootstrap_ci(d, n_boot=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_stats(tag_a, tag_b, key):
    ra = {r["pair_id"]: r for r in load_csv(tag_a)}
    rb = {r["pair_id"]: r for r in load_csv(tag_b)}
    ids = sorted(set(ra) & set(rb))
    a = np.array([float(ra[i][key]) for i in ids])
    b = np.array([float(rb[i][key]) for i in ids])
    d = a - b
    lo, hi = bootstrap_ci(d)
    try:
        p = float(stats.wilcoxon(d).pvalue)
    except Exception:
        p = float("nan")
    return {"n": len(ids), "delta": float(d.mean()), "lo": lo, "hi": hi, "p": p}


def ptex(p):
    if p != p:
        return "--"
    if p < 1e-4:
        return "$<10^{-4}$"
    return "%.4f" % p


def main():
    out = {"stats": {}, "friedman": {}}
    for tag, name in BASELINES:
        out["stats"][tag] = {k: paired_stats("main_ours_noquant", "main_" + tag, k)
                             for k in KEYS}
    main_tags = ["main_gatys", "main_diffusest", "main_styleid", "main_zstar",
                 "main_ours", "main_ours_noquant"]
    for k in KEYS:
        cols = []
        for t in main_tags:
            rows = {r["pair_id"]: float(r[k]) for r in load_csv(t)}
            cols.append(rows)
        ids = sorted(set.intersection(*[set(c) for c in cols]))
        mat = np.array([[c[i] for i in ids] for c in cols]).T
        st, p = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
        out["friedman"][k] = {"chi2": float(st), "p": float(p), "n": len(ids),
                              "k": mat.shape[1]}

    path = os.path.join(MET, "stats_noquant.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", path)

    for tag, name in BASELINES:
        cells = []
        for k in KEYS:
            x = out["stats"][tag][k]
            cells.append("%+.4f [%+.4f, %+.4f] & %s"
                         % (x["delta"], x["lo"], x["hi"], ptex(x["p"])))
        print(name + " & " + " & ".join(cells) + " \\\\")
    fr = out["friedman"]["lpips"]
    print("Friedman lpips: chi2=%.2f p=%s n=%d k=%d"
          % (fr["chi2"], ptex(fr["p"]), fr["n"], fr["k"]))
    for k in ("ssm_c", "ssc"):
        fr = out["friedman"][k]
        print("Friedman %s: chi2=%.2f p=%s n=%d k=%d"
              % (k, fr["chi2"], ptex(fr["p"]), fr["n"], fr["k"]))


if __name__ == "__main__":
    main()
