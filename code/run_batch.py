"""Batch driver for the TOPS revision experiments.

Example
-------
python run_batch.py --pairs bench/pairs_main.csv --out_dir out/main/ours \
    --model_dir /root/autodl-tmp/models/blipdiffusion --latents_dir latents
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from diffusers import PNDMScheduler

from pnp_style import BLIP, PNP
from preprocess_style import Preprocess, permute_patches, seed_everything
from tops_config import CFG, LAYER_GROUPS, as_dict, set_cfg
from latents_cache import ensure_latents, latents_key


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True, help="csv with pair_id,content,style[,style2]")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_dir", default="/root/autodl-tmp/models/blipdiffusion")
    p.add_argument("--latents_dir", default="latents")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddpm_steps", type=int, default=1000)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    # method knobs
    p.add_argument("--num_prototypes", type=int, default=32)
    p.add_argument("--quant_mode", default="kmeans",
                   choices=["kmeans", "kmeans_rand", "random", "pool", "none"])
    p.add_argument("--kmeans_iters", type=int, default=5)
    p.add_argument("--beta", type=float, default=0.6)
    p.add_argument("--no_rgsa", action="store_true")
    p.add_argument("--no_conv_inject", action="store_true")
    p.add_argument("--blocks", default="4-11")
    p.add_argument("--interp_alpha", type=float, default=1.0)
    p.add_argument("--interp_match", default="none", choices=["none", "hungarian"],
                   help="diagnostic interpolation variant: align the two prototype sets "
                        "with the Hungarian algorithm and interpolate the prototypes")
    p.add_argument("--save_heatmap", action="store_true")
    p.add_argument("--heatmap_dir", default="heatmaps")
    p.add_argument("--tag", default="run")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


class Cfg:
    def __init__(self, a):
        self.device = a.device
        self.ddim_steps = a.ddim_steps
        self.guidance_scale = a.guidance_scale
        self.seed = a.seed


def main():
    a = parse_args()
    seed_everything(a.seed)

    blocks = LAYER_GROUPS.get(a.blocks, None)
    if blocks is None:
        raise SystemExit(f"unknown block group {a.blocks}; known: {list(LAYER_GROUPS)}")

    set_cfg(num_prototypes=a.num_prototypes, quant_mode=a.quant_mode,
            kmeans_iters=a.kmeans_iters, beta=a.beta,
            use_rgsa=not a.no_rgsa, use_conv_inject=not a.no_conv_inject,
            attn_blocks=blocks, interp_alpha=a.interp_alpha,
            interp_match=a.interp_match, seed=a.seed,
            save_heatmap=a.save_heatmap, heatmap_dir=a.heatmap_dir, heatmap_tag=a.tag)

    rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    n_style = 2 if "style2" in rows[0] else 1
    set_cfg(n_style=n_style)
    print(f"[cfg] {json.dumps(as_dict(), ensure_ascii=False)}", flush=True)
    print(f"[data] {len(rows)} pairs, n_style={n_style}", flush=True)

    pipe = BLIP.from_pretrained(a.model_dir, torch_dtype=torch.float16,
                                safety_checker=None).to(a.device)
    scheduler = PNDMScheduler.from_pretrained(a.model_dir, subfolder="scheduler")
    scheduler.set_timesteps(a.ddpm_steps)

    pre = Preprocess(pipe, a.device, scheduler=scheduler)
    pnp = PNP(pipe, Cfg(a))

    os.makedirs(a.out_dir, exist_ok=True)
    meta_path = os.path.join(a.out_dir, "_runs.jsonl")
    cache = {}

    def get_lat(path, tag=""):
        if path not in cache:
            cache[path] = ensure_latents(pre, path, a.latents_dir, tag, a.ddpm_steps, a.device)
        return cache[path]

    # Every reference is inverted *before* the first attention patch is installed: the
    # patched self-attention assumes the [content, style(s), uncond, cond] batch layout,
    # which a single-image inversion does not have.  The trajectory is cached on disk, so
    # this is a one-off cost that is shared by every method and every experiment.
    refs = []
    for r in rows:
        for p in [r["content"], r["style"]] + ([r["style2"]] if n_style == 2 else []):
            if p not in refs:
                refs.append(p)
    print(f"[invert] {len(refs)} unique references", flush=True)
    for p in refs:
        get_lat(p)

    for r in rows:
        out_png = os.path.join(a.out_dir, f"{r['pair_id']}.png")
        if os.path.exists(out_png) and not a.overwrite:
            continue
        c_lat, c_keys, c_inv = get_lat(r["content"])
        s_paths = [r["style"]] + ([r["style2"]] if n_style == 2 else [])
        s_lats = []
        for sp in s_paths:
            sl, sk, sinv = get_lat(sp)
            s_lats.append(sl)
        seed_everything(a.seed)
        torch.cuda.reset_peak_memory_stats()
        imgs, dt = pnp.run_pnp(c_lat, s_lats, s_paths, out_png)
        rec = {
            "pair_id": r["pair_id"], "content": r["content"], "style": r["style"],
            "style2": r.get("style2", ""), "out": out_png,
            "denoise_time_s": round(dt, 3),
            "decode_time_s": round(getattr(pipe, "last_decode_time", 0.0), 3),
            "content_inversion_time_s": c_inv, "seed": a.seed, "cfg": as_dict(),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
        }
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {r['pair_id']}  {dt:.2f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
