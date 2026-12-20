"""Compose Figure 6 (attention diagnostics) from the heat-map PNGs of one pair.

usage: python make_fig_heatmap.py <ours_dir> <noquant_dir> <out.pdf> [layer_tag]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ours_dir, noq_dir, out_pdf = sys.argv[1:4]
layer = sys.argv[4] if len(sys.argv) > 4 else "L2_1_t480"

ROWS = [("attn", "Attention to the\nhighest-variance key"),
        ("entropy", "Normalised\nkey-axis entropy")]
COLS = [("Hard injection, Eq. (3)\n1024 style keys", noq_dir, "noquant"),
        ("Prototype injection, Eq. (5)\n32 prototypes", ours_dir, "ours")]

fig, axes = plt.subplots(2, 2, figsize=(5.6, 5.9))
for i, (tag, label) in enumerate(ROWS):
    for j, (name, d, prefix) in enumerate(COLS):
        ax = axes[i][j]
        p = os.path.join(d, f"{prefix}_{layer}_{tag}.png")
        if os.path.exists(p):
            ax.imshow(Image.open(p))
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        if i == 0:
            ax.set_title(name, fontsize=8.5)
        if j == 0:
            ax.set_ylabel(label, fontsize=8.5)
fig.suptitle("Target-branch attention, up_blocks[2].attentions[1], t = 480",
             fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(out_pdf, bbox_inches="tight",
            dpi=int(os.environ.get("FIG_DPI", "300")))
print("wrote", out_pdf)
