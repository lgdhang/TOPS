"""Sampling stage for the TOPS revision (dual-track attention + CFG)."""

import os
import time
from typing import List, Optional, Union

import PIL.Image
import torch
import torch.nn as nn
from diffusers.pipelines import BlipDiffusionPipeline
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput

from pnp_utils_style import (register_attention_control_efficient,
                             register_conv_control_efficient, register_time)
from preprocess_style import load_square
from tops_config import CFG, n_total

NEGATIVE_PROMPT = (
    "over-exposure, under-exposure, saturated, duplicate, out of frame, lowres, "
    "cropped, worst quality, low quality, jpeg artifacts, morbid, mutilated, "
    "out of frame, ugly, bad anatomy, bad proportions, deformed, blurry, duplicate"
)


class PNP(nn.Module):
    def __init__(self, pipe, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.pipe = pipe
        self.pipe.scheduler.set_timesteps(config.ddim_steps, device=self.device)

    def init_pnp(self, conv_injection_t, qk_injection_t):
        if qk_injection_t >= 0:
            self.qk_injection_timesteps = self.pipe.scheduler.timesteps[:qk_injection_t]
        else:
            self.qk_injection_timesteps = []
        if conv_injection_t >= 0:
            self.conv_injection_timesteps = self.pipe.scheduler.timesteps[:conv_injection_t]
        else:
            self.conv_injection_timesteps = []
        register_attention_control_efficient(self.pipe, self.qk_injection_timesteps)
        register_conv_control_efficient(self.pipe, self.conv_injection_timesteps)
        return self.qk_injection_timesteps

    def run_pnp(self, content_latents, style_latents_list, style_files, out_path):
        pnp_f_t = int(self.config.ddim_steps * 1.0)
        pnp_attn_t = int(self.config.ddim_steps * 1.0)
        content_step = self.init_pnp(conv_injection_t=pnp_f_t, qk_injection_t=pnp_attn_t)

        cond_subject, tgt_subject, text_prompt_input = "", "", ""
        # Every reference contributes a query embedding; they are blended with the
        # same alpha as the attention mixture, so alpha = 1 / alpha = 0 reproduce the
        # single-style results of Style 1 / Style 2.
        cond_images = [load_square(p) for p in style_files]
        guidance_scale = self.config.guidance_scale
        num_inference_steps = self.config.ddim_steps

        init_latents = content_latents[-1].unsqueeze(0).to(self.device)

        torch.cuda.synchronize()
        t0 = time.time()
        out = self.pipe(
            content_latents,
            style_latents_list,
            text_prompt_input,
            cond_images,
            cond_subject,
            tgt_subject,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            neg_prompt=NEGATIVE_PROMPT,
            latents=init_latents,
            height=512,
            width=512,
            content_step=content_step,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out.images[0].save(out_path)
        return out.images, dt


class BLIP(BlipDiffusionPipeline):
    @torch.no_grad()
    def __call__(
        self,
        content_latents,
        style_latents_list,
        prompt: List[str],
        reference_image,
        source_subject_category: List[str],
        target_subject_category: List[str],
        latents: Optional[torch.FloatTensor] = None,
        guidance_scale: float = 7.5,
        content_step=None,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        generator=None,
        neg_prompt: Optional[str] = "",
        prompt_strength: float = 1.0,
        prompt_reps: int = 20,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ):
        device = self._execution_device
        nt = n_total()
        n_style = nt - 3

        if isinstance(reference_image, (list, tuple)):
            ref_images = list(reference_image)
        else:
            ref_images = [reference_image]
        ref_pixels = [self.image_processor.preprocess(
            im, image_mean=self.config.mean, image_std=self.config.std,
            return_tensors="pt")["pixel_values"].to(device) for im in ref_images]

        if isinstance(prompt, str):
            prompt = [prompt]
        if isinstance(source_subject_category, str):
            source_subject_category = [source_subject_category]
        if isinstance(target_subject_category, str):
            target_subject_category = [target_subject_category]
        batch_size = len(prompt)

        prompt = self._build_prompt(prompts=prompt, tgt_subjects=target_subject_category,
                                    prompt_strength=prompt_strength, prompt_reps=prompt_reps)
        alpha = CFG["interp_alpha"] if len(ref_pixels) > 1 else 1.0
        query_embeds = None
        for j, px in enumerate(ref_pixels):
            w = alpha if j == 0 else (1.0 - alpha)
            qe = self.get_query_embeddings(px, source_subject_category)
            query_embeds = w * qe if query_embeds is None else query_embeds + w * qe
        text_embeddings = self.encode_prompt(query_embeds, prompt, device)

        do_cfg = guidance_scale > 1.0
        if do_cfg:
            max_length = self.text_encoder.text_model.config.max_position_embeddings
            uncond_input = self.tokenizer([neg_prompt] * batch_size, padding="max_length",
                                          max_length=max_length, return_tensors="pt")
            uncond_embeddings = self.text_encoder(
                input_ids=uncond_input.input_ids.to(device), ctx_embeddings=None)[0]
            # content ref + style refs + target uncond use the negative prompt embedding
            text_embeddings = torch.cat([uncond_embeddings] * (n_style + 2) + [text_embeddings])

        self.scheduler.set_timesteps(num_inference_steps)

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            register_time(self, t.item())

            content_lat = content_latents[t].unsqueeze(0)
            style_lats = [sl[t].unsqueeze(0) for sl in style_latents_list]
            if do_cfg:
                latent_model_input = torch.cat([content_lat] + style_lats + [latents] * 2)
            else:
                latent_model_input = latents
            latent_model_input = latent_model_input.to(torch.float16)

            noise_pred = self.unet(
                latent_model_input,
                timestep=t,
                encoder_hidden_states=text_embeddings,
                down_block_additional_residuals=None,
                mid_block_additional_residual=None,
            )["sample"]

            if do_cfg:
                chunks = noise_pred.chunk(nt)
                noise_pred_uncond, noise_pred_text = chunks[-2], chunks[-1]
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = self.scheduler.step(noise_pred, t, latents)["prev_sample"]

        t_dec0 = time.time()
        latents = latents.half()
        image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)
        torch.cuda.synchronize()
        self.last_decode_time = time.time() - t_dec0
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)
