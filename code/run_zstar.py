"""Driver for the Z* baseline (Z*: Zero-shot Style Transfer via Attention Rearrangement).

The official implementation (``repos/ZStar``) is used unmodified: ``zstar/diffuser_utils.py``
(``ZstarPipeline``), ``zstar/zstar.py`` (``ReweightCrossAttentionControl``) and
``zstar/zstar_utils.py`` are imported as they are.  Only two things are replaced:

* the ``__main__`` block of ``demo.py`` is replaced by a loop over the pair list, and
* the ``NullInversion`` helper of ``demo.py`` is copied verbatim into this file, because
  ``demo.py`` executes the whole demo at import time and therefore cannot be imported.

All hyper-parameters are the official defaults of ``demo.py`` (start step 5, end step 30,
layer indices [20, 22, 24, 26, 28, 30], 30 DDIM steps, guidance scale 7.5, 10 inner
null-text steps).  The images are preprocessed exactly like for every other method in this
study (shorter side resized to 512, centre crop), so the comparison is not confounded by
the 560x560 resolution of the official demo.  The model is run in fp32, as in the
official demo.

The per-content-image null-text inversion and the per-style-image DDIM inversion are
cached on disk, because both are independent of the paired stylisation.
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.functional as nnf
from PIL import Image
from torch.optim.adam import Adam

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ZSTAR_DIR = "/root/autodl-tmp/repos/ZStar"
sys.path.insert(0, ZSTAR_DIR)

# --- stubs for the two imports that are only needed by the official demo script -------
import importlib.machinery as _machinery

_cv2 = types.ModuleType("cv2")
_cv2.__spec__ = _machinery.ModuleSpec("cv2", None)
sys.modules.setdefault("cv2", _cv2)

_pl = types.ModuleType("pytorch_lightning")


def _seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


_pl.seed_everything = _seed_everything
_pl.__spec__ = _machinery.ModuleSpec("pytorch_lightning", None)
sys.modules.setdefault("pytorch_lightning", _pl)

import ptp_utils                                              # noqa: E402
import zstar.diffuser_utils as dz                             # noqa: E402
from zstar.zstar import ReweightCrossAttentionControl         # noqa: E402
from zstar.zstar_utils import AttentionBase, regiter_attention_editor_diffusers  # noqa: E402

sys.path.pop(0)

from diffusers import DDIMScheduler                           # noqa: E402
from preprocess_style import load_square, seed_everything     # noqa: E402

# --- official defaults of demo.py -----------------------------------------------------
TARGET_IMG_SIZE = 512
TOTAL_STEP = 30
NUM_DDIM_STEPS = TOTAL_STEP
GUIDANCE_SCALE = 7.5
START_STEP = 5
END_STEP = 30
LAYER_INDEX = [20, 22, 24, 26, 28, 30]
SEED = 9999


# ======================================================================================
# NullInversion -- copied verbatim from the official demo.py
# ======================================================================================
class NullInversion:

    def prev_step(self, model_output, timestep, sample):
        prev_timestep = (timestep
                         - self.scheduler.config.num_train_timesteps
                         // self.scheduler.num_inference_steps)
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        alpha_prod_t_prev = (self.scheduler.alphas_cumprod[prev_timestep]
                             if prev_timestep >= 0 else self.scheduler.final_alpha_cumprod)
        beta_prod_t = 1 - alpha_prod_t
        pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * model_output
        prev_sample = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction
        return prev_sample

    def next_step(self, model_output, timestep, sample):
        timestep, next_timestep = (min(timestep
                                       - self.scheduler.config.num_train_timesteps
                                       // self.scheduler.num_inference_steps, 999),
                                   timestep)
        alpha_prod_t = (self.scheduler.alphas_cumprod[timestep]
                        if timestep >= 0 else self.scheduler.final_alpha_cumprod)
        alpha_prod_t_next = self.scheduler.alphas_cumprod[next_timestep]
        beta_prod_t = 1 - alpha_prod_t
        next_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        next_sample_direction = (1 - alpha_prod_t_next) ** 0.5 * model_output
        next_sample = alpha_prod_t_next ** 0.5 * next_original_sample + next_sample_direction
        return next_sample

    def get_noise_pred_single(self, latents, t, context):
        return self.model.unet(latents, t, encoder_hidden_states=context)["sample"]

    def get_noise_pred(self, latents, t, is_forward=True, context=None):
        latents_input = torch.cat([latents] * 2)
        if context is None:
            context = self.context
        guidance_scale = 1 if is_forward else GUIDANCE_SCALE
        noise_pred = self.model.unet(latents_input, t, encoder_hidden_states=context)["sample"]
        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
        if is_forward:
            latents = self.next_step(noise_pred, t, latents)
        else:
            latents = self.prev_step(noise_pred, t, latents)
        return latents

    @torch.no_grad()
    def latent2image(self, latents, return_type="np"):
        latents = 1 / 0.18215 * latents.detach()
        image = self.model.vae.decode(latents)["sample"]
        if return_type == "np":
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
            image = (image * 255).astype(np.uint8)
        return image

    @torch.no_grad()
    def image2latent(self, image):
        with torch.no_grad():
            if type(image) is Image:
                image = np.array(image)
            if type(image) is torch.Tensor and image.dim() == 4:
                latents = image
            else:
                image = torch.from_numpy(image).float() / 127.5 - 1
                image = image.permute(2, 0, 1).unsqueeze(0).to("cuda")
                latents = self.model.vae.encode(image)["latent_dist"].mean
                latents = latents * 0.18215
        return latents

    @torch.no_grad()
    def init_prompt(self, prompt):
        uncond_input = self.model.tokenizer([""], padding="max_length",
                                            max_length=self.model.tokenizer.model_max_length,
                                            return_tensors="pt")
        uncond_embeddings = self.model.text_encoder(uncond_input.input_ids.to(self.model.device))[0]
        text_input = self.model.tokenizer([prompt], padding="max_length",
                                          max_length=self.model.tokenizer.model_max_length,
                                          truncation=True, return_tensors="pt")
        text_embeddings = self.model.text_encoder(text_input.input_ids.to(self.model.device))[0]
        self.context = torch.cat([uncond_embeddings, text_embeddings])
        self.prompt = prompt

    @torch.no_grad()
    def ddim_loop(self, latent):
        uncond_embeddings, cond_embeddings = self.context.chunk(2)
        all_latent = [latent]
        latent = latent.clone().detach()
        for i in range(NUM_DDIM_STEPS):
            t = self.model.scheduler.timesteps[len(self.model.scheduler.timesteps) - i - 1]
            noise_pred = self.get_noise_pred_single(latent, t, cond_embeddings)
            latent = self.next_step(noise_pred, t, latent)
            all_latent.append(latent)
        return all_latent

    @property
    def scheduler(self):
        return self.model.scheduler

    @torch.no_grad()
    def ddim_inversion(self, image):
        latent = self.image2latent(image)
        image_rec = self.latent2image(latent)
        ddim_latents = self.ddim_loop(latent)
        return image_rec, ddim_latents

    def null_optimization(self, latents, num_inner_steps, epsilon):
        uncond_embeddings, cond_embeddings = self.context.chunk(2)
        uncond_embeddings_list = []
        latent_cur = latents[-1]
        for i in range(NUM_DDIM_STEPS):
            uncond_embeddings = uncond_embeddings.clone().detach()
            uncond_embeddings.requires_grad = True
            optimizer = Adam([uncond_embeddings], lr=1e-2 * (1.0 - i / 100.0))
            latent_prev = latents[len(latents) - i - 2]
            t = self.model.scheduler.timesteps[i]
            with torch.no_grad():
                noise_pred_cond = self.get_noise_pred_single(latent_cur, t, cond_embeddings)
            for j in range(num_inner_steps):
                noise_pred_uncond = self.get_noise_pred_single(latent_cur, t, uncond_embeddings)
                noise_pred = noise_pred_uncond + GUIDANCE_SCALE * (noise_pred_cond - noise_pred_uncond)
                latents_prev_rec = self.prev_step(noise_pred, t, latent_cur)
                loss = nnf.mse_loss(latents_prev_rec, latent_prev)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if loss.item() < epsilon + i * 2e-5:
                    break
            uncond_embeddings_list.append(uncond_embeddings[:1].detach())
            with torch.no_grad():
                context = torch.cat([uncond_embeddings, cond_embeddings])
                latent_cur = self.get_noise_pred(latent_cur, t, False, context)
        return uncond_embeddings_list

    def invert(self, image_tensor, prompt, num_inner_steps=10, early_stop_epsilon=1e-5):
        self.init_prompt(prompt)
        ptp_utils.register_attention_control(self.model, None)
        image_rec, ddim_latents = self.ddim_inversion(image_tensor)
        uncond_embeddings = self.null_optimization(ddim_latents, num_inner_steps,
                                                  early_stop_epsilon)
        return (image_tensor, image_rec), ddim_latents, ddim_latents[-1], uncond_embeddings

    def __init__(self, model):
        scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012,
                                  beta_schedule="scaled_linear", clip_sample=False,
                                  set_alpha_to_one=False)
        self.model = model
        self.tokenizer = self.model.tokenizer
        self.model.scheduler.set_timesteps(NUM_DDIM_STEPS)
        self.prompt = None
        self.context = None


# ======================================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", default="/root/autodl-tmp/zstar_cache")
    p.add_argument("--model_dir", default="/root/autodl-tmp/models/stable-diffusion-v1-5")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--start_step", type=int, default=START_STEP)
    p.add_argument("--layer_index", type=int, nargs="+", default=LAYER_INDEX)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def to_tensor(pil, device):
    arr = np.array(pil).astype(np.float32) / 127.5 - 1.0
    return torch.tensor(arr).unsqueeze(0).permute(0, 3, 1, 2).to(device)


def main():
    a = parse_args()
    seed_everything(a.seed)
    device = torch.device("cuda")
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.cache_dir, exist_ok=True)

    rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    print(f"[data] {len(rows)} pairs", flush=True)

    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012,
                              beta_schedule="scaled_linear", clip_sample=False,
                              set_alpha_to_one=False)
    model = dz.ZstarPipeline.from_pretrained(
        a.model_dir, scheduler=scheduler, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False).to(device)
    dz.model = model                       # the official __call__ reads this module global
    null_inversion = NullInversion(model)

    meta_path = os.path.join(a.out_dir, "_runs.jsonl")

    for r in rows:
        out_png = os.path.join(a.out_dir, f"{r['pair_id']}.png")
        if os.path.exists(out_png) and not a.overwrite:
            continue
        t0 = time.time()

        content_key = os.path.splitext(os.path.basename(r["content"]))[0]
        # the style cache key must contain the parent directory, otherwise the permuted
        # references of the layout-sensitivity experiment would reuse the inversion of
        # the original reference (identical file names, different directories)
        style_key = (os.path.basename(os.path.dirname(r["style"])) + "__"
                     + os.path.splitext(os.path.basename(r["style"]))[0])
        c_cache = os.path.join(a.cache_dir, f"content_{content_key}.pkl")
        s_cache = os.path.join(a.cache_dir, f"style_{style_key}.pkl")

        content_image = to_tensor(load_square(r["content"]), device)
        # NullInversion.image2latent expects a numpy array / PIL image (a 4-dim tensor is
        # treated as an already-encoded latent by the official implementation)
        content_np = np.array(load_square(r["content"]))

        if os.path.isfile(c_cache):
            with open(c_cache, "rb") as f:
                content_latent_list, x_t, uncond_embeddings = pickle.load(f)
        else:
            t1 = time.time()
            _, content_latent_list, x_t, uncond_embeddings = null_inversion.invert(
                content_np, "")
            with open(c_cache, "wb") as f:
                pickle.dump([content_latent_list, x_t, uncond_embeddings], f)
            print(f"[invert-content] {content_key} {time.time() - t1:.1f}s", flush=True)

        style_image = to_tensor(load_square(r["style"]), device)
        if os.path.isfile(s_cache):
            with open(s_cache, "rb") as f:
                style_latent_list = pickle.load(f)
        else:
            t1 = time.time()
            editor = AttentionBase()
            regiter_attention_editor_diffusers(model, editor)
            _, style_latent_list = model.invert(style_image, "", guidance_scale=7.5,
                                                num_inference_steps=TOTAL_STEP,
                                                return_intermediates=True)
            with open(s_cache, "wb") as f:
                pickle.dump(style_latent_list, f)
            print(f"[invert-style] {style_key} {time.time() - t1:.1f}s", flush=True)

        start_code_content = x_t.expand(2, -1, -1, -1)
        prompts = ["", ""]

        editor = ReweightCrossAttentionControl(a.start_step, END_STEP,
                                               layer_idx=a.layer_index,
                                               total_steps=TOTAL_STEP,
                                               content_img_name=None)
        regiter_attention_editor_diffusers(model, editor)

        image_stylized = model(prompts, latents=start_code_content, guidance_scale=7.5,
                               uncond_embeddings=uncond_embeddings,
                               num_inference_steps=TOTAL_STEP, height=TARGET_IMG_SIZE,
                               width=TARGET_IMG_SIZE,
                               ref_intermediate_latents=[content_latent_list, style_latent_list])

        # the second element of the batch is the content branch, i.e. the stylised image
        img = image_stylized[-1:].detach().float().cpu()
        arr = (img.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()[0]
        Image.fromarray(arr).save(out_png)

        dt = time.time() - t0
        rec = {"pair_id": r["pair_id"], "content": r["content"], "style": r["style"],
               "out": out_png, "time_s": round(dt, 3), "seed": a.seed,
               "cfg": {"start_step": a.start_step, "end_step": END_STEP,
                       "layer_index": a.layer_index, "steps": TOTAL_STEP,
                       "guidance_scale": GUIDANCE_SCALE, "res": TARGET_IMG_SIZE},
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)}
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[done] {r['pair_id']}  {dt:.2f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
