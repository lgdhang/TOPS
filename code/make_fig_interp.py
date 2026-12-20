"""Compose Figure 10 (style interpolation between two references).

usage: python make_fig_interp.py <pairs_interp.csv> <interp_root> <out.pdf>
The directories under <interp_root> are named a1.0, a0.75, a0.5, a0.25, a0.0 and contain
one PNG per pair id.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

pairs_csv, root, out_pdf = sys.argv[1:4]
ALPHAS = ["1.0", "0.75", "0.5", "0.25", "0.0"]

rows = list(csv.DictReader(open(pairs_csv, encoding="utf-8")))
ncol = 2 + len(ALPHAS) + 1
fig, axes = plt.subplots(len(rows), ncol, figsize=(1.55 * ncol, 1.62 * len(rows)))
if len(rows) == 1:
    axes = [axes]

for i, r in enumerate(rows):
    pid = r["pair_id"]
    cells = [("Content", r["content"]), ("Style 1", r["style"])]
    for a in ALPHAS:
        cells.append((f"$\\alpha$={a}", os.path.join(root, f"a{a}", pid + ".png")))
    cells.append(("Style 2", r["style2"]))
    for j, (name, path) in enumerate(cells):
        ax = axes[i][j]
        if os.path.exists(path):
            ax.imshow(Image.open(path))
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        if i == 0:
            ax.set_title(name, fontsize=8)
fig.tight_layout()
fig.savefig(out_pdf, bbox_inches="tight",
            dpi=int(os.environ.get("FIG_DPI", "300")))
print("wrote", out_pdf)
