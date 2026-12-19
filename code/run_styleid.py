"""Driver for the StyleID baseline.

The official diffusers implementation of StyleID is used unmodified
(``repos/StyleID/diffusers_implementation``); this file only replaces its ``__main__``
block by a loop over the pair list and points the model loading at the local SD 1.5
checkpoint.  The reference images are preprocessed exactly like for every other method
in this study (shorter side resized to 512, centre crop), so that all methods see
identical inputs.

Hyper-parameters: the official defaults of the diffusers implementation are used
(``T = 1.5``, ``gamma = 0.75``, injection layers 7-11, 20 DDIM steps).
"""

import argparse
import csv
import json
import os
import sys
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SID_DIR = "/root/autodl-tmp/repos/StyleID/diffusers_implementation"
sys.path.insert(0, SID_DIR)

# the official module imports cv2 only to read the images, which this driver does with
# PIL; a stub keeps the official code importable without pulling OpenCV in.
import importlib.machinery as _machinery
_cv2_stub = types.ModuleType("cv2")
_cv2_stub.__spec__ = _machinery.ModuleSpec("cv2", None)
sys.modules.setdefault("cv2", _cv2_stub)

import stable_diffusion as sid_sd                     # noqa: E402
import run_styleid_diffusers as sid                   # noqa: E402

sys.path.pop(0)

from diffusers import DDIMScheduler, StableDiffusionPipeline   # noqa: E402
from preprocess_style import load_square, seed_everything      # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_dir", default="/root/autodl-tmp/models/stable-diffusion-v1-5")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddim_steps", type=int, default=20)
    p.add_argument("--tau", type=float, default=1.5)
    p.add_argument("--gamma", type=float, default=0.75)
    p.add_argument("--layers", type=int, nargs="+", default=[7, 8, 9, 10, 11])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


class Cfg:
    def __init__(self, a):
        self.T = a.tau
        self.gamma = a.gamma
        self.layers = a.layers
        self.without_init_adain = False
        self.without_attn_injection = False
        self.ddim_steps = a.ddim_steps
        self.sd_version = "1.5"


def load_local_sd(model_dir, device, dtype):
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    vae = AutoencoderKL.from_pretrained(model_dir, subfolder="vae", torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(model_dir, subfolder="unet",
                                                torch_dtype=dtype)
    text_encoder = CLIPTextModel.from_pretrained(model_dir, subfolder="text_encoder",
                                                 torch_dtype=dtype)
    tokenizer = CLIPTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
    vae.to(device); text_encoder.to(device); unet.to(device)
    scheduler = DDIMScheduler.from_pretrained(model_dir, subfolder="scheduler")
    return vae, tokenizer, text_encoder, unet, scheduler


def to_tensor(pil, device, dtype):
    arr = np.array(pil).astype(np.float32)
    arr = arr / 127.5 - 1
    return torch.tensor(arr).unsqueeze(0).permute(0, 3, 1, 2).to(device=device, dtype=dtype)


def main():
    a = parse_args()
    seed_everything(a.seed)
    device, dtype = a.device, torch.float16

    rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    print(f"[data] {len(rows)} pairs", flush=True)

    vae, tokenizer, text_encoder, unet, scheduler = load_local_sd(a.model_dir, device, dtype)
    scheduler.set_timesteps(a.ddim_steps)

    # the official module reads these as module globals
    sid.vae, sid.unet, sid.scheduler = vae, unet, scheduler
    sid.tokenizer, sid.text_encoder = tokenizer, text_encoder
    sid.device, sid.guidance_scale = device, 0.0

    cfg = Cfg(a)
    params = {"gamma": a.gamma, "tau": a.tau, "injection_layers": a.layers}
    wrapper = sid.style_transfer_module(unet, vae, text_encoder, tokenizer, scheduler,
                                        cfg, style_transfer_params=params)
    # ``reverse_process`` still refers to the module-level wrapper of the official script
    sid.unet_wrapper = wrapper

    os.makedirs(a.out_dir, exist_ok=True)
    meta_path = os.path.join(a.out_dir, "_runs.jsonl")

    for r in rows:
        out_png = os.path.join(a.out_dir, f"{r['pair_id']}.png")
        if os.path.exists(out_png) and not a.overwrite:
            continue
        t0 = time.time()

        for k in list(wrapper.attn_features.keys()):
            wrapper.attn_features[k] = {}
        wrapper.attn_features_modify = {}

        denoise_kwargs = wrapper.get_text_condition(None)
        wrapper.trigger_get_qkv = True
        wrapper.trigger_modify_qkv = False

        style_latent = sid_sd.encode_latent(
            to_tensor(load_square(r["style"]), device, dtype), vae)
        _, latents = wrapper.invert_process(style_latent, denoise_kwargs=denoise_kwargs)
        style_latent = latents[-1]
        style_features = {k: dict(d) for k, d in wrapper.attn_features.items()}

        for k in list(wrapper.attn_features.keys()):
            wrapper.attn_features[k] = {}
        content_latent = sid_sd.encode_latent(
            to_tensor(load_square(r["content"]), device, dtype), vae)
        _, latents = wrapper.invert_process(content_latent, denoise_kwargs=denoise_kwargs)
        content_latent = latents[-1]
        content_features = {k: dict(d) for k, d in wrapper.attn_features.items()}

        for layer_name in style_features.keys():
            wrapper.attn_features_modify[layer_name] = {}
            for t in scheduler.timesteps:
                t = t.item()
                wrapper.attn_features_modify[layer_name][t] = (
                    content_features[layer_name][t][0],
                    style_features[layer_name][t][1],
                    style_features[layer_name][t][2])

        wrapper.trigger_get_qkv = False
        wrapper.trigger_modify_qkv = True

        latent_cs = (content_latent - content_latent.mean(dim=(2, 3), keepdim=True)) / \
                    (content_latent.std(dim=(2, 3), keepdim=True) + 1e-4) * \
                    style_latent.std(dim=(2, 3), keepdim=True) + \
                    style_latent.mean(dim=(2, 3), keepdim=True)

        images, _ = wrapper.reverse_process(latent_cs, denoise_kwargs=denoise_kwargs)
        arr = (images[-1] / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
        arr = (arr * 255).round().astype("uint8")[0]
        from PIL import Image
        Image.fromarray(arr).save(out_png)

        dt = time.time() - t0
        rec = {"pair_id": r["pair_id"], "content": r["content"], "style": r["style"],
               "out": out_png, "time_s": round(dt, 3), "seed": a.seed,
               "cfg": {"tau": a.tau, "gamma": a.gamma, "layers": a.layers,
                       "ddim_steps": a.ddim_steps},
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)}
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {r['pair_id']}  {dt:.2f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
