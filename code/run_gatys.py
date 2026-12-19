"""Gatys et al. (2016) baseline, implemented by us.

The optimisation baseline needs no external checkpoint, so it is the only classical
(non-diffusion) baseline that can be re-run under the new 500-pair protocol within the
revision period.  The VGG-19 feature extractor, the Gram matrices and the
pre-processing are the ones used by the evaluation code, so the baseline is optimised
and evaluated with exactly the same feature definitions.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/root/autodl-tmp/eval")

from eval_metrics import (VGG, PREP_VGG, STYLE_LAYERS, CONTENT_LAYERS,   # noqa: E402
                          map_vgg19_keys, load_pil)
from preprocess_style import load_square, seed_everything                # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gram_n(x):
    """Gram matrix normalised by the number of elements (Gatys' definition)."""
    b, c, h, w = x.shape
    f = x.reshape(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def build_vgg():
    official = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
    vgg = VGG().to(DEVICE).eval()
    vgg.load_state_dict(map_vgg19_keys(official.state_dict()), strict=False)
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg


def stylize(vgg, content_img, style_img, steps=500, lr=0.01,
            content_weight=1.0, style_weight=1e6):
    c = PREP_VGG(content_img).unsqueeze(0).to(DEVICE)
    s = PREP_VGG(style_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        c_feats = vgg(c, CONTENT_LAYERS)
        s_feats = vgg(s, STYLE_LAYERS)
        s_grams = [gram_n(f) for f in s_feats]

    x = c.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        out = vgg(x, STYLE_LAYERS + CONTENT_LAYERS)
        style_out = out[: len(STYLE_LAYERS)]
        content_out = out[len(STYLE_LAYERS):]
        l_style = sum(F.mse_loss(gram_n(g), sg)
                      for g, sg in zip(style_out, s_grams))
        l_content = F.mse_loss(content_out[0], c_feats[0])
        loss = content_weight * l_content + style_weight * l_style
        loss.backward()
        opt.step()
    return x.detach()


def to_pil(x):
    """Undo PREP_VGG (BGR, mean-subtracted, [0,255]) and return a PIL image."""
    v = x[0].clone()
    v = v[torch.LongTensor([2, 1, 0])]                 # BGR -> RGB
    v = v + torch.tensor([0.40760392, 0.45795686, 0.48501961],
                         device=v.device).view(3, 1, 1) * 255
    v = (v / 255).clamp(0, 1)
    return Image.fromarray((v.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--content_weight", type=float, default=1.0)
    ap.add_argument("--style_weight", type=float, default=1e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    rows = list(csv.DictReader(open(args.pairs, encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[data] {len(rows)} pairs, steps={args.steps}", flush=True)

    vgg = build_vgg()
    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "_runs.jsonl")

    for r in rows:
        out_png = os.path.join(args.out_dir, f"{r['pair_id']}.png")
        if os.path.exists(out_png) and not args.overwrite:
            continue
        c_img = load_square(r["content"])
        s_img = load_square(r["style"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        x = stylize(vgg, c_img, s_img, steps=args.steps, lr=args.lr,
                    content_weight=args.content_weight, style_weight=args.style_weight)
        torch.cuda.synchronize()
        dt = time.time() - t0
        to_pil(x).save(out_png)
        rec = {"pair_id": r["pair_id"], "content": r["content"], "style": r["style"],
               "out": out_png, "denoise_time_s": round(dt, 3), "steps": args.steps,
               "content_weight": args.content_weight, "style_weight": args.style_weight,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)}
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {r['pair_id']}  {dt:.2f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
