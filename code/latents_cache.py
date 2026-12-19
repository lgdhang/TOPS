"""Shared DDIM-inversion cache.

The inversion of a reference image is a method-independent preprocessing step: every
method in this study inverts the same 512x512 image with the same 1000-step PNDM
schedule and the same empty prompt.  Caching the trajectory once therefore makes the
comparison fair (all methods see identical inputs) and saves about one GPU hour.
"""

import os
import time

import torch


def latents_key(path_img):
    """Unique cache key for an image.

    The parent directory is part of the key because the layout-sensitivity experiment
    writes permuted copies of the style references under different directories with
    the *same* file name; without the directory the permuted reference would silently
    reuse the latents of the original reference.
    """
    stem = os.path.splitext(os.path.basename(path_img))[0]
    parent = os.path.basename(os.path.dirname(os.path.abspath(path_img)))
    return f"{parent}__{stem}"


def ensure_latents(model, path_img, lat_dir, tag, num_steps, device):
    """Invert `path_img` once and cache the full trajectory."""
    key = latents_key(path_img)
    if tag:
        key = f"{key}__{tag}"
    out = os.path.join(lat_dir, f"{key}.pt")
    if os.path.exists(out):
        d = torch.load(out, map_location="cpu")
        return d["latents"].to(device), d["keys"], d.get("inversion_time", None)
    os.makedirs(lat_dir, exist_ok=True)
    t0 = time.time()
    latents, keys = model.invert(path_img, num_steps=num_steps)
    inv_t = time.time() - t0
    torch.save({"latents": latents.detach().cpu(), "keys": keys, "inversion_time": inv_t}, out)
    print(f"[invert] {key}  {inv_t:.1f}s", flush=True)
    return latents, keys, inv_t
