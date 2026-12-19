"""Quantitative summary of the style-interpolation grid.

For every alpha of the interpolation grid we report how much of Style 1 and of Style 2
is present in the result: the style loss with respect to each of the two references, the
CLIP-style score with respect to the genre of each reference, and the LPIPS to the
content image, which shows that the structure is not affected by the mixture.

usage: python eval_interp.py --pairs pairs_interp.csv --root out/interp \
           --genres impressionism,post_impressionism,... --art_ckpt ... \
           --csv_out metrics/interp.csv --json_out metrics/interp.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/eval")
from eval_metrics import (DEVICE, LOSS_LAYERS, PREP_VGG, STYLE_LAYERS, TFM,  # noqa: E402
                          Backbones, corr, find_out, genre_of, gram, load_pil, self_sim)

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True)
ap.add_argument("--root", required=True, help="directory with a<alpha> sub-directories")
ap.add_argument("--alphas", nargs="+", default=["1.0", "0.75", "0.5", "0.25", "0.0"])
ap.add_argument("--genres", required=True)
ap.add_argument("--art_ckpt", required=True)
ap.add_argument("--csv_out", required=True)
ap.add_argument("--json_out", required=True)
a = ap.parse_args()

genres = a.genres.split(",")
rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
bb = Backbones(a.art_ckpt)

os.makedirs(os.path.dirname(a.csv_out) or ".", exist_ok=True)
f = open(a.csv_out, "w", newline="", encoding="utf-8")
w = csv.DictWriter(f, fieldnames=["alpha", "pair_id", "style_loss_1", "style_loss_2",
                                  "clip_style_1", "clip_style_2", "lpips", "ssm_c"])
w.writeheader()

summary = {}
for alpha in a.alphas:
    d = os.path.join(a.root, "a" + alpha)
    acc = {"style_loss_1": [], "style_loss_2": [], "clip_style_1": [],
           "clip_style_2": [], "lpips": [], "ssm_c": []}
    for r in rows:
        op = find_out(d, r["pair_id"])
        if op is None:
            continue
        c, s1, s2, g = (load_pil(r["content"]), load_pil(r["style"]),
                        load_pil(r["style2"]), load_pil(op))
        gt, ot = TFM(c).unsqueeze(0).to(DEVICE), TFM(g).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            cf = bb.vgg(PREP_VGG(c).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            f1 = bb.vgg(PREP_VGG(s1).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            f2 = bb.vgg(PREP_VGG(s2).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            gf = bb.vgg(PREP_VGG(g).unsqueeze(0).to(DEVICE), LOSS_LAYERS)
            sl1 = float(np.mean([F.mse_loss(gram(gf[i]), gram(f1[i])).item()
                                 for i in range(len(STYLE_LAYERS))]))
            sl2 = float(np.mean([F.mse_loss(gram(gf[i]), gram(f2[i])).item()
                                 for i in range(len(STYLE_LAYERS))]))
            lp = float(bb.lpips(ot, gt).item())
            ssm = corr(self_sim(gf[2]), self_sim(cf[2]))
            fi = bb.clip_image(g)
            c1 = float((fi * bb.clip_text(f"a {genre_of(r['style'], genres)} painting")
                        ).sum().item())
            c2 = float((fi * bb.clip_text(f"a {genre_of(r['style2'], genres)} painting")
                        ).sum().item())
        w.writerow({"alpha": alpha, "pair_id": r["pair_id"], "style_loss_1": sl1,
                    "style_loss_2": sl2, "clip_style_1": c1, "clip_style_2": c2,
                    "lpips": lp, "ssm_c": ssm})
        f.flush()
        for k, v in [("style_loss_1", sl1), ("style_loss_2", sl2), ("clip_style_1", c1),
                     ("clip_style_2", c2), ("lpips", lp), ("ssm_c", ssm)]:
            acc[k].append(v)
    summary[alpha] = {"n": len(acc["lpips"]),
                      **{k: float(np.mean(v)) if v else None for k, v in acc.items()}}
f.close()
with open(a.json_out, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
