# -*- coding: utf-8 -*-
"""Regenerate supp_tables_leak.tex with both variants of our architecture.

The table used to contain only the prototype path; the recommended
configuration (hard injection, main_ours_noquant) is now the first "Ours" row.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
M = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, os.pardir, "metrics")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, os.pardir, "supp",
                                                         "supp_tables_leak.tex")

ORDER = [("gatys", "Gatys"), ("diffusest", "DiffuseST"), ("styleid", "StyleID"),
         ("zstar", "Z*"), ("noquant", "Ours"), ("ours", "Ours (prototype path)")]

COLS = ["ls_lpips", "ssc_orig", "ssc_perm", "ls_ssc",
        "lpips_content_orig", "lpips_content_perm"]


def mean(rows, col):
    return sum(float(r[col]) for r in rows) / len(rows)


def fmt(x, col):
    if col == "ls_ssc":
        return "%+.3f" % x if abs(x) >= 5e-4 else "-0.000"
    return "%.3f" % x


lines = []
for key, label in ORDER:
    path = os.path.join(M, "leak50_%s.csv" % key)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    perms = sorted({r["perm"] for r in rows})
    blocks = []
    for p in perms:
        g = [r for r in rows if r["perm"] == p]
        blocks.append([mean(g, c) for c in COLS])
        cells = " & ".join(fmt(blocks[-1][i], COLS[i]) for i in range(len(COLS)))
        lines.append("%s & permutation %d & %s \\\\" % (label, int(p) + 1, cells))
    avg = [sum(b[i] for b in blocks) / len(blocks) for i in range(len(COLS))]
    cells = " & ".join(fmt(avg[i], COLS[i]) for i in range(len(COLS)))
    lines.append("%s & mean & %s \\\\" % (label, cells))
    lines.append("\\midrule")
    print(label, ["%.4f" % v for v in avg])

body = "\n".join(lines)
# drop the trailing \midrule of the last block
body = body[: body.rfind("\\midrule")].rstrip()

tex = r"""\begin{table}[htbp]
\centering
\caption{Full results of the layout-sensitivity experiment on the first 50 pairs of the leakage subset, which is the subset reported in the manuscript. Every pair contributes two measurements, one per permutation. $\mathrm{SSC}_{\mathrm{orig}}$ and $\mathrm{SSC}_{\mathrm{perm}}$ are the correlations with the self-similarity matrix of the original reference for the run with the original and with the permuted reference. ``Ours'' is the recommended configuration, the hard injection of all $HW$ style tokens, and ``Ours (prototype path)'' is the optional clustering variant.}
\label{tab:leakfull}
\small
\begin{tabular}{llrrrrrr}
\toprule
Method & Run & LS $\downarrow$ & $\mathrm{SSC}_{\mathrm{orig}}$ $\downarrow$ & $\mathrm{SSC}_{\mathrm{perm}}$ $\downarrow$ & $\Delta$SSC & LPIPS$_c$ orig & LPIPS$_c$ perm \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % body

with open(OUT, "w", encoding="utf-8", newline="") as f:
    f.write(tex)
print("written", OUT)
