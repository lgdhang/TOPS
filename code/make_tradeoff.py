"""Content--style trade-off of our method and of DiffuseST on the same 100 pairs.

Reads the per-configuration summaries written by ``eval_metrics.py`` (one JSON per
configuration) and the bootstrap intervals written by ``eval_bootstrap.py``, and writes

  * ``tradeoff.tex``  -- the LaTeX body of Table ``table:tradeoff``
  * ``tradeoff.pdf``  -- the trade-off figure (LPIPS against ArtFID)

Both methods are swept along their own trade-off parameter on identical pairs, against
the same held-out pool, so a point of one curve can be compared with the point of the
other curve at the same level of content distortion.
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OURS = [("0.2", "trade_ours_beta0.2"), ("0.4", "trade_ours_beta0.4"),
        ("0.6", "trade_ours_beta0.6"), ("0.8", "trade_ours_beta0.8"),
        ("1.0", "trade_ours_beta1.0")]
NOQ = [("0.2", "trade_noquant_beta0.2"), ("0.4", "trade_noquant_beta0.4"),
       ("0.6", "trade_noquant_beta0.6"), ("0.8", "trade_noquant_beta0.8"),
       ("1.0", "trade_noquant_beta1.0")]
DST = [("0.4", "trade_diffusest_a0.4"), ("0.6", "trade_diffusest_a0.6"),
       ("0.8", "trade_diffusest_a0.8"), ("1.0", "trade_diffusest_a1.0")]
SID = [("1.0", "trade_styleid_tau1.0"), ("1.25", "trade_styleid_tau1.25"),
       ("1.5", "trade_styleid_tau1.5")]
GROUPS = [("Ours", r"\beta", OURS, "#1f77b4", "o", "Ours, prototypes ($\\beta$)"),
          ("Ours (hard injection)", r"\beta", NOQ, "#2ca02c", "^",
           "Ours, hard injection ($\\beta$)"),
          ("DiffuseST", r"\alpha", DST, "#d62728", "s", "DiffuseST ($\\alpha$)"),
          ("StyleID", r"\tau", SID, "#9467bd", "D", "StyleID ($\\tau$)")]


def load(met, name):
    p = os.path.join(met, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def per_pair(met, name, key):
    p = os.path.join(met, name + ".csv")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [float(r[key]) for r in csv.DictReader(f) if r.get(key)]


def fmt(v, nd=2):
    return "--" if v is None else ("%." + str(nd) + "f") % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="/root/autodl-tmp/metrics")
    ap.add_argument("--boot", default="/root/autodl-tmp/metrics/bootstrap_tradeoff.json")
    ap.add_argument("--tex_out", default="/root/autodl-tmp/supp/tradeoff.tex")
    ap.add_argument("--fig_out", default="/root/autodl-tmp/fig/tradeoff.pdf")
    args = ap.parse_args()

    boot = {}
    if os.path.exists(args.boot):
        with open(args.boot, encoding="utf-8") as f:
            boot = json.load(f).get("methods", {})

    def row(label, name, param):
        s = load(args.metrics, name)
        if s is None:
            return None
        b = boot.get(name, {})
        ssm = per_pair(args.metrics, name, "ssm_c")
        dino = per_pair(args.metrics, name, "dino_copy")
        return {
            "label": label, "name": name, "param": param,
            "artfid": s.get("artfid_style_pool"), "fid": s.get("fid_art_style_pool"),
            "lpips": float(np.mean(per_pair(args.metrics, name, "lpips") or [np.nan])),
            "ssm_c": float(np.mean(ssm)) if ssm else None,
            "dino": float(np.mean(dino)) if dino else None,
            "artfid_ci": b.get("artfid_ci"), "lpips_ci": b.get("lpips_ci"),
            "n": s.get("n_pairs"),
        }

    curves = []
    for label, symbol, spec, colour, marker, legend in GROUPS:
        rows = [r for r in (row(label, n, p) for p, n in spec) if r]
        curves.append((label, symbol, rows, colour, marker, legend))

    # ---------------------------------------------------------------- LaTeX table
    lines = []
    for gi, (label, symbol, rows, _c, _m, _l) in enumerate(curves):
        for i, r in enumerate(rows):
            ci = r["artfid_ci"]
            ci_s = "[%s, %s]" % (fmt(ci[0]), fmt(ci[1])) if ci else "--"
            lp = r["lpips_ci"]
            lp_s = "[%s, %s]" % (fmt(lp[0], 3), fmt(lp[1], 3)) if lp else "--"
            name = label if i == 0 else ""
            lines.append("%s & $%s=%s$ & %s & %s & %s & %s & %s & %s \\\\" % (
                name, symbol, r["param"], fmt(r["artfid"]), ci_s, fmt(r["lpips"], 3),
                lp_s, fmt(r["ssm_c"], 3), fmt(r["dino"], 3)))
        if gi < len(curves) - 1:
            lines.append("\\midrule")
    os.makedirs(os.path.dirname(args.tex_out) or ".", exist_ok=True)
    # The file is \input inside a tabular.  \input appends a \relax after the content of
    # the file, which would start a new cell, so the last row must not end with \\ and
    # the manuscript supplies the row terminator after the \input.
    text = "\n".join(lines)
    if text.endswith(" \\\\"):
        text = text[:-3]
    with open(args.tex_out, "w", encoding="utf-8") as f:
        f.write(text)

    # -------------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for label, symbol, rows, colour, marker, legend in curves:
        if not rows:
            continue
        xs = [r["lpips"] for r in rows]
        ys = [r["artfid"] for r in rows]
        order = np.argsort(xs)
        xs = [xs[i] for i in order]
        ys = [ys[i] for i in order]
        ax.plot(xs, ys, marker=marker, color=colour, label=legend, lw=1.6, ms=5)
        for r in rows:
            ax.annotate(r["param"], (r["lpips"], r["artfid"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7,
                        color=colour)
    ax.set_xlabel("LPIPS to the content image ($\\downarrow$)")
    ax.set_ylabel("ArtFID ($\\downarrow$)")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig_out) or ".", exist_ok=True)
    fig.savefig(args.fig_out)
    print("wrote", args.tex_out, args.fig_out)
    for label, symbol, rows, _c, _m, _l in curves:
        for r in rows:
            print(r["name"], "ArtFID", fmt(r["artfid"]), "LPIPS", fmt(r["lpips"], 3),
                  "SSM-C", fmt(r["ssm_c"], 3), "DINO", fmt(r["dino"], 3))


if __name__ == "__main__":
    main()
