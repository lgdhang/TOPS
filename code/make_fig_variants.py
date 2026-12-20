"""Compose the prototype-vs-hard-injection comparison figure (Figure 5) from the
outputs that were already produced for the 500-pair test set.  No new generation.

usage: python make_fig_variants.py <pairs_csv> <ours_dir> <noquant_dir> <out.pdf>
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

pairs_csv, ours_dir, noq_dir, out_pdf = sys.argv[1:5]

GENRES = ["impressionism", "post_impressionism", "expressionism",
          "abstract_expressionism", "surrealism"]

rows = list(csv.DictReader(open(pairs_csv)))
content = rows[0]["content"]
sel = [r for r in rows if r["content"] == content]
picks, seen, genres = [], set(), []
for r in sel:
    base = os.path.basename(r["style"])
    for g in GENRES:
        if base.startswith(g + "_") and g not in seen:
            seen.add(g)
            picks.append(r)
            genres.append(g)
            break

n = len(picks)
fig, axes = plt.subplots(3, n + 1, figsize=(2.0 * (n + 1), 6.1))
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

axes[0][0].imshow(Image.open(content))
axes[0][0].set_title("Content", fontsize=9)
axes[1][0].axis("off")
axes[1][0].text(0.5, 0.5, "Ours\n(prototype injection,\nEq. 11)", ha="center",
                va="center", fontsize=9)
axes[2][0].axis("off")
axes[2][0].text(0.5, 0.5, "Ours\n(hard injection,\nEq. 3)", ha="center",
                va="center", fontsize=9)

for j, (r, g) in enumerate(zip(picks, genres), start=1):
    axes[0][j].imshow(Image.open(r["style"]))
    axes[0][j].set_title(g.replace("_", " "), fontsize=9)
    for i, d in ((1, ours_dir), (2, noq_dir)):
        p = os.path.join(d, r["pair_id"] + ".png")
        if os.path.exists(p):
            axes[i][j].imshow(Image.open(p))
        else:
            axes[i][j].text(0.5, 0.5, "missing", ha="center", va="center", fontsize=8)

fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.03, hspace=0.03)
fig.savefig(out_pdf, dpi=int(os.environ.get("FIG_DPI", "300")))
print("wrote", out_pdf, "content", os.path.basename(content), "styles", n)
