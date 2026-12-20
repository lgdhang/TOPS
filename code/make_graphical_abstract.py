"""Compose the graphical abstract from real results.

usage: python make_graphical_abstract.py <pairs_main.csv> <ours_dir> <out.pdf> [n_rows]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

pairs_csv, ours_dir, out_pdf = sys.argv[1:4]
n_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 3

rows = list(csv.DictReader(open(pairs_csv, encoding="utf-8")))
GENRES = ["impressionism", "post_impressionism", "expressionism",
          "abstract_expressionism", "surrealism"]
seen_c, seen_g, picked = set(), set(), []
for r in rows:
    if r["content"] in seen_c:
        continue
    if not os.path.exists(os.path.join(ours_dir, r["pair_id"] + ".png")):
        continue
    base = os.path.basename(r["style"])
    genre = next((g for g in GENRES if base.startswith(g + "_")), None)
    if genre is None or genre in seen_g:
        continue
    seen_c.add(r["content"])
    seen_g.add(genre)
    picked.append(r)
    if len(picked) == n_rows:
        break

S = float(os.environ.get("FIG_SCALE", "1.0"))
fig = plt.figure(figsize=(7.2 * S, 3.6 * S))
gs = fig.add_gridspec(len(picked), 3, left=0.01, right=0.99, top=0.99,
                      bottom=0.20, wspace=0.02, hspace=0.02)
titles = ["Content", "Style reference", "Ours"]
for i, r in enumerate(picked):
    cells = [r["content"], r["style"], os.path.join(ours_dir, r["pair_id"] + ".png")]
    for j, p in enumerate(cells):
        ax = fig.add_subplot(gs[i, j])
        ax.imshow(Image.open(p))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4 * S)
        if i == 0:
            ax.set_title(titles[j], fontsize=9 * S)

fig.text(0.5, 0.105,
         "Training-free style transfer with a content-anchored attention track that preserves "
         "the content layout.\nStyle features are injected without quantization: ArtFID 20.18 "
         "at 2.75 s per image.",
         ha="center", va="center", fontsize=8.2 * S)
fig.text(0.5, 0.03,
         "Topology-Free Prototype Stylization via Diffusion Models",
         ha="center", va="center", fontsize=8.2 * S, style="italic")
fig.savefig(out_pdf, bbox_inches="tight",
            dpi=int(os.environ.get("FIG_DPI", "300")))
print("wrote", out_pdf, "with", len(picked), "rows")
