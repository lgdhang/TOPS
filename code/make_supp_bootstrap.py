"""Supplementary table with the bootstrap intervals of the set-level metrics.

Reads the JSON written by ``eval_bootstrap.py`` for the main table and writes a complete
LaTeX table environment, because the supplementary material inputs whole tables.  A second
JSON with the hard-injection variant of our method can be given with ``--boot2``; it is
appended as one more method row together with its difference against DiffuseST, which is the
comparison behind the statement that the architecture matches the strongest baseline.
"""

import argparse
import json
import os

ORDER = ["main_ours", "main_diffusest", "main_styleid", "main_zstar", "main_gatys"]
LABEL = {"main_ours": "Ours", "main_diffusest": "DiffuseST", "main_styleid": "StyleID",
         "main_zstar": "Z*", "main_gatys": "Gatys",
         "main_ours_noquant": "Ours (hard injection)"}


def f(v, nd=2):
    return "--" if v is None else ("%." + str(nd) + "f") % v


def ci(pair, nd=2):
    if not pair:
        return "--"
    return "[%s, %s]" % (f(pair[0], nd), f(pair[1], nd))


def method_row(label, v):
    return "%s & %s %s & %s %s & %s %s \\\\" % (
        label, f(v["artfid"]), ci(v.get("artfid_ci")),
        f(v["fid"]), ci(v.get("fid_ci")),
        f(v["lpips"], 3), ci(v.get("lpips_ci"), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", default="/root/autodl-tmp/metrics/bootstrap_main.json")
    ap.add_argument("--boot2", default="/root/autodl-tmp/metrics/bootstrap_noquant.json")
    ap.add_argument("--out", default="/root/autodl-tmp/supp/supp_tables_bootstrap.tex")
    args = ap.parse_args()

    with open(args.boot, encoding="utf-8") as fh:
        d = json.load(fh)
    m, diff = d["methods"], d["differences"]

    extra, extra_diff = None, None
    if args.boot2 and os.path.exists(args.boot2):
        with open(args.boot2, encoding="utf-8") as fh:
            d2 = json.load(fh)
        if d2.get("n_pairs") == d.get("n_pairs") and "main_ours_noquant" in d2["methods"]:
            extra = d2["methods"]["main_ours_noquant"]
            key = "main_ours_noquant_minus_main_diffusest_"
            if key + "artfid" in d2["differences"]:
                extra_diff = d2["differences"]

    rows = []
    for k in ORDER:
        if k not in m:
            continue
        rows.append(method_row(LABEL.get(k, k), m[k]))
        if k == "main_ours" and extra is not None:
            rows.append(method_row(LABEL["main_ours_noquant"], extra))
    rows.append("\\midrule")
    for k in ORDER[1:]:
        key = "main_ours_minus_%s_" % k
        if key + "artfid" not in diff:
            continue
        a, fi, lp = diff[key + "artfid"], diff[key + "fid"], diff[key + "lpips"]
        rows.append("$\\Delta$ (Ours $-$ %s) & %s %s & %s %s & %s %s \\\\" % (
            LABEL.get(k, k), f(a["diff"]), ci(a["ci"]), f(fi["diff"]), ci(fi["ci"]),
            f(lp["diff"], 3), ci(lp["ci"], 3)))
    if extra_diff is not None:
        key = "main_ours_noquant_minus_main_diffusest_"
        a, fi, lp = (extra_diff[key + n] for n in ("artfid", "fid", "lpips"))
        rows.append("$\\Delta$ (hard injection $-$ DiffuseST) & %s %s & %s %s & %s %s \\\\" % (
            f(a["diff"]), ci(a["ci"]), f(fi["diff"]), ci(fi["ci"]),
            f(lp["diff"], 3), ci(lp["ci"], 3)))

    tex = """\\begin{table}[htbp]
\\centering
\\caption{Bootstrap intervals of the set-level metrics on the %d-pair test set. The
intervals are the 2.5--97.5 percentiles of %d resamples of the evaluated pairs, with the
Fr\\'echet distance recomputed on every resample against the fixed held-out pool of %d
style images; the same resample is used for every method, so the intervals of the
differences are the intervals of the paired comparisons.}
\\label{tab:bootstrap}
\\begin{tabular}{lccc}
\\toprule
Method & ArtFID $\\downarrow$ & FID $\\downarrow$ & LPIPS $\\downarrow$ \\\\
\\midrule
%s
\\bottomrule
\\end{tabular}
\\end{table}
""" % (d["n_pairs"], d["n_boot"], d["pool_size"], "\n".join(rows))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
