"""Latent inversion for the TOPS revision.

Differences from the submitted implementation:
  * images are resized so that the shorter side is 512 and then centre-cropped to
    512x512 (the submitted code only resized the shorter side, which contradicts the
    description in the manuscript);
  * the inverted trajectory is stored as one tensor file instead of 1000 files;
  * a patch-permutation helper is provided for the layout-sensitivity experiment.
"""

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_timesteps(scheduler, num_inference_steps, strength):
    init_timestep = min(int(num_inference_steps * strength), num_inference_steps)
    t_start = max(num_inference_steps - init_timestep, 0)
    timesteps = scheduler.timesteps[t_start:]
    return timesteps, num_inference_steps - t_start


def load_square(image_path, size=512):
    """Resize the shorter side to `size` and centre-crop to size x size."""
    img = Image.open(image_path).convert("RGB")
    img = T.Resize(size)(img)
    img = T.CenterCrop(size)(img)
    return img


def permute_patches(img, grid=8, seed=0):
    """Permute the patches of a grid x grid partition of the image.

    The multiset of local textures and the global palette are preserved, the spatial
    arrangement is destroyed. Used by the layout-sensitivity experiment.
    """
    rng = np.random.RandomState(seed)
    w, h = img.size
    pw, ph = w // grid, h // grid
    patches = []
    for i in range(grid):
        for j in range(grid):
            box = (j * pw, i * ph, (j + 1) * pw, (i + 1) * ph)
            patches.append(img.crop(box))
    order = rng.permutation(len(patches))
    out = Image.new("RGB", (w, h))
    for idx, p in enumerate(order):
        i, j = idx // grid, idx % grid
        out.paste(patches[p], (j * pw, i * ph))
    return out


class Preprocess(nn.Module):
    def __init__(self, blip_diffusion_pipe, device, scheduler=None, sd_version="2.1"):
        super().__init__()
        self.device = device
        self.sd_version = sd_version
        self.vae = blip_diffusion_pipe.vae
        self.unet = blip_diffusion_pipe.unet
        self.tokenizer = blip_diffusion_pipe.tokenizer
        self.text_encoder = blip_diffusion_pipe.text_encoder
        self.scheduler = scheduler if scheduler is not None else blip_diffusion_pipe.scheduler

    @torch.no_grad()
    def get_text_embeds(self, prompt, negative_prompt, device="cuda"):
        text_input = self.tokenizer(
            prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt")
        text_embeddings = self.text_encoder(input_ids=text_input.input_ids.to(device))[0]
        uncond_input = self.tokenizer(
            negative_prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt")
        uncond_embeddings = self.text_encoder(input_ids=uncond_input.input_ids.to(device))[0]
        return torch.cat([uncond_embeddings, text_embeddings])

    @torch.no_grad()
    def encode_imgs(self, imgs):
        imgs = 2 * imgs - 1
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            posterior = self.vae.encode(imgs).latent_dist
            return posterior.mean * 0.18215

    @torch.no_grad()
    def load_img(self, image_path, size=512):
        image_pil = load_square(image_path, size)
        return T.ToTensor()(image_pil).unsqueeze(0).to(self.device, dtype=self.vae.dtype)

    @torch.no_grad()
    def ddim_inversion(self, cond, latent):
        """Deterministic inversion over the full 1000-step schedule."""
        timesteps = reversed(self.scheduler.timesteps)          # 0 -> T
        all_latents, keys = [], []
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            for i, t in enumerate(tqdm(timesteps, desc="inversion", leave=False)):
                alpha_prod_t = self.scheduler.alphas_cumprod[t]
                alpha_prod_t_prev = (self.scheduler.alphas_cumprod[timesteps[i - 1]]
                                     if i > 0 else self.scheduler.final_alpha_cumprod)
                mu = alpha_prod_t ** 0.5
                mu_prev = alpha_prod_t_prev ** 0.5
                sigma = (1 - alpha_prod_t) ** 0.5
                sigma_prev = (1 - alpha_prod_t_prev) ** 0.5

                cond_batch = cond.repeat(latent.shape[0], 1, 1)
                eps = self.unet(latent, t, encoder_hidden_states=cond_batch).sample
                pred_x0 = (latent - sigma_prev * eps) / mu_prev
                latent = mu * pred_x0 + sigma * eps
                all_latents.append(latent)
                keys.append(int(t))
        return torch.cat(all_latents), keys

    @torch.no_grad()
    def invert(self, image_path, num_steps=1000, inversion_prompt=""):
        self.scheduler.set_timesteps(num_steps)
        cond = self.get_text_embeds(inversion_prompt, "")[1].unsqueeze(0)
        image = self.load_img(image_path)
        latent = self.encode_imgs(image)
        latents, keys = self.ddim_inversion(cond, latent)
        return latents, keys
