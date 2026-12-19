"""Driver for the DiffuseST baseline (official implementation, unmodified modules).

The official DiffuseST code lives in ``diffusest_official/`` and is imported with that
directory at the front of ``sys.path`` so that its ``pnp_utils_style`` is the one that
is used.  The DDIM inversion of the references is shared with the TOPS runs (identical
scheduler, identical image, identical 1000-step schedule), so the two methods see
exactly the same inputs; this also keeps the comparison fair and saves one GPU hour.

Hyper-parameter: ``--alpha`` is the content-constraint weight of DiffuseST, i.e. the
fraction of the 50 denoising steps during which the *content* reference is injected
(the remaining steps inject the style reference).
"""

import argparse
import csv
import json
import os
import sys
import time

import torch
from diffusers import PNDMScheduler

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_DIR = os.path.join(HERE, "diffusest_official")

# The official modules import each other with plain names, so they have to be imported
# while their directory is first on sys.path.  Afterwards the directory is removed and
# the cached modules are dropped, so that the *revision* modules of this repository are
# the ones that later imports resolve to.
sys.path.insert(0, OFFICIAL_DIR)
import pnp_style as official_pnp                     # noqa: E402
import pnp_utils_style as official_utils             # noqa: E402
sys.path.pop(0)
for _name in ("pnp_style", "pnp_utils_style", "preprocess_style"):
    sys.modules.pop(_name, None)

DST_BLIP = official_pnp.BLIP
register_attention_control_efficient = official_utils.register_attention_control_efficient
register_conv_control_efficient = official_utils.register_conv_control_efficient

from preprocess_style import Preprocess, load_square, seed_everything  # noqa: E402
from latents_cache import ensure_latents                        # noqa: E402

NEGATIVE_PROMPT = (
    "over-exposure, under-exposure, saturated, duplicate, out of frame, lowres, "
    "cropped, worst quality, low quality, jpeg artifacts, morbid, mutilated, "
    "out of frame, ugly, bad anatomy, bad proportions, deformed, blurry, duplicate"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_dir", default="/root/autodl-tmp/models/blipdiffusion")
    p.add_argument("--latents_dir", default="latents")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddpm_steps", type=int, default=1000)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--alpha", type=float, default=1.0)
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

    rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    print(f"[data] {len(rows)} pairs, alpha={a.alpha}", flush=True)

    pipe = DST_BLIP.from_pretrained(a.model_dir, torch_dtype=torch.float16,
                                    safety_checker=None).to(a.device)
    scheduler = PNDMScheduler.from_pretrained(a.model_dir, subfolder="scheduler")
    scheduler.set_timesteps(a.ddpm_steps)

    pre = Preprocess(pipe, a.device, scheduler=scheduler)
    cfg = Cfg(a)
    os.makedirs(a.out_dir, exist_ok=True)
    meta_path = os.path.join(a.out_dir, "_runs.jsonl")
    cache = {}

    def get_lat(path):
        if path not in cache:
            cache[path] = ensure_latents(pre, path, a.latents_dir, "", a.ddpm_steps, a.device)
        return cache[path]

    # Invert every reference before the first attention patch is installed (the patched
    # self-attention assumes the [ref, uncond, cond] batch layout of the sampling loop).
    refs = []
    for r in rows:
        for p in (r["content"], r["style"]):
            if p not in refs:
                refs.append(p)
    print(f"[invert] {len(refs)} unique references", flush=True)
    for p in refs:
        get_lat(p)

    for r in rows:
        out_png = os.path.join(a.out_dir, f"{r['pair_id']}.png")
        if os.path.exists(out_png) and not a.overwrite:
            continue
        c_lat, _, c_inv = get_lat(r["content"])
        s_lat, _, s_inv = get_lat(r["style"])

        pipe.scheduler.set_timesteps(a.ddim_steps, device=a.device)
        n_inj = int(a.ddim_steps * a.alpha)
        inj_ts = pipe.scheduler.timesteps[:n_inj] if n_inj > 0 else []
        register_attention_control_efficient(pipe, inj_ts)
        register_conv_control_efficient(pipe, inj_ts)

        cond_image = load_square(r["style"])
        init_latents = c_lat[-1].unsqueeze(0).to(a.device)
        seed_everything(a.seed)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = pipe(
            c_lat, s_lat, "", cond_image, "", "",
            guidance_scale=a.guidance_scale,
            num_inference_steps=a.ddim_steps,
            neg_prompt=NEGATIVE_PROMPT,
            latents=init_latents,
            height=512, width=512,
            content_step=inj_ts,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0

        out.images[0].save(out_png)
        rec = {"pair_id": r["pair_id"], "content": r["content"], "style": r["style"],
               "out": out_png, "denoise_time_s": round(dt, 3), "alpha": a.alpha,
               "content_inversion_time_s": c_inv, "style_inversion_time_s": s_inv,
               "seed": a.seed,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)}
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {r['pair_id']}  {dt:.2f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
