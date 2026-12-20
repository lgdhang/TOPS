# -*- coding: utf-8 -*-
"""Qualitative comparison produced under the protocol of the revision.

Rows are chosen deterministically: for the k-th genre of the benchmark, the pair formed
by the k-th test content image and the first style image of that genre.  No example is
selected on the basis of the results.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

GENRES = ["impressionism", "post_impressionism", "expressionism",
          "abstract_expressionism", "surrealism"]
LABELS = ["Content", "Style", "Gatys", "DiffuseST", "StyleID", "Z*", "Ours (TOPS)"]
METHODS = ["gatys", "diffusest", "styleid", "zstar", "ours_noquant"]


def load_pairs(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_rows(pairs, n_rows=5):
    contents = []
    for p in pairs:
        if p["content"] not in contents:
            contents.append(p["content"])
    rows = []
    for k in range(min(n_rows, len(GENRES))):
        genre = GENRES[k]
        content = contents[k % len(contents)]
        for p in pairs:
            if p["content"] != content:
                continue
            if os.path.basename(p["style"]).startswith(genre + "_"):
                rows.append(p)
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--out_pdf", required=True)
    ap.add_argument("--out_png", default="")
    a = ap.parse_args()

    pairs = load_pairs(a.pairs)
    rows = pick_rows(pairs)
    if not rows:
        raise SystemExit("no rows selected")

    n = len(rows)
    fig, axes = plt.subplots(n, len(LABELS), figsize=(2.1 * len(LABELS), 2.15 * n))
    if n == 1:
        axes = [axes]
    for i, p in enumerate(rows):
        files = [p["content"], p["style"]]
        for m in METHODS:
            files.append(os.path.join(a.out_root, m, p["pair_id"] + ".png"))
        for j, f in enumerate(files):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if os.path.isfile(f):
                ax.imshow(Image.open(f).convert("RGB"))
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=7)
                print("missing:", f)
            if i == 0:
                ax.set_title(LABELS[j], fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01,
                        wspace=0.03, hspace=0.03)
    fig.savefig(a.out_pdf, bbox_inches="tight",
                dpi=int(os.environ.get("FIG_DPI", "300")))
    if a.out_png:
        fig.savefig(a.out_png, dpi=140, bbox_inches="tight")
    print("rows:", [r["pair_id"] for r in rows])
    print("wrote", a.out_pdf)


if __name__ == "__main__":
    main()
