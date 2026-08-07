import random
from diffusers.pipelines import BlipDiffusionPipeline
from diffusers import DDIMScheduler, PNDMScheduler
from diffusers.pipelines.blip_diffusion.pipeline_blip_diffusion import EXAMPLE_DOC_STRING
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils import load_image
from diffusers.utils.doc_utils import replace_example_docstring
import numpy as np
import torch
import glob
from typing import List, Optional, Union
import PIL.Image
import os
from pathlib import Path
import torch.nn as nn
import torchvision.transforms as T
from torchvision import transforms
import argparse
from PIL import Image
import yaml
from tqdm import tqdm
from transformers import logging

from pnp_utils_style import *               

import time

def load_img1(image_path):
    image_pil = T.Resize(512)(Image.open(image_path).convert("RGB"))
    return image_pil


class PNP(nn.Module):
    def __init__(self, pipe, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.pipe = pipe
        self.pipe.scheduler.set_timesteps(config.ddim_steps, device=self.device)

    # 7.1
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
    

    def run_pnp(
        self, 
        content_latents, 
        style_latents, 
        style_file, 
        content_fn="content", 
        style_fn="style"
    ):
        pnp_f_t = int(self.config.ddim_steps * 1.0) 
        pnp_attn_t = int(self.config.ddim_steps * 1.0) 
        content_step = self.init_pnp(conv_injection_t=pnp_f_t, qk_injection_t=pnp_attn_t)
        cond_subject = ""
        tgt_subject = ""
        text_prompt_input = ""
        cond_image = load_img1(style_file)
        guidance_scale = 7.5
        num_inference_steps = 50
        negative_prompt = "over-exposure, under-exposure, saturated, " \
        "duplicate, out of frame, lowres, cropped, worst quality, " \
        "low quality, jpeg artifacts, morbid, mutilated, out of frame, " \
        "ugly, bad anatomy, bad proportions, deformed, blurry, duplicate"
        
        init_latents = content_latents[-1].unsqueeze(0).to(self.device)

        output = self.pipe(
            content_latents,
            style_latents,
            text_prompt_input,
            cond_image,            
            cond_subject,
            tgt_subject,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            neg_prompt=negative_prompt,
            latents=init_latents,
            height=512,
            width=512,
            content_step=content_step,
        ).images

        cbase = os.path.basename(content_fn)
        sbase = os.path.basename(style_fn)
        output[0].save(f'{self.config.output_dir}/{cbase}+{sbase}.png')
        return output
        
    
class BLIP(BlipDiffusionPipeline):    
    @torch.no_grad()
    def __call__(
        self,
        content_latents,
        style_latents,
        prompt: List[str],
        reference_image: PIL.Image.Image,
        source_subject_category: List[str],
        target_subject_category: List[str],
        latents: Optional[torch.FloatTensor] = None,
        guidance_scale: float = 7.5,
        content_step = None,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        neg_prompt: Optional[str] = "",
        prompt_strength: float = 1.0,
        prompt_reps: int = 20,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ):
        device = self._execution_device

        reference_image = self.image_processor.preprocess(
            reference_image, 
            image_mean=self.config.mean, 
            image_std=self.config.std, 
            return_tensors="pt",
        )["pixel_values"]
        reference_image = reference_image.to(device)

        if isinstance(prompt, str):
            prompt = [prompt]
        if isinstance(source_subject_category, str):
            source_subject_category = [source_subject_category]
        if isinstance(target_subject_category, str):
            target_subject_category = [target_subject_category]

        batch_size = len(prompt)

        prompt = self._build_prompt(
            prompts=prompt,
            tgt_subjects=target_subject_category,
            prompt_strength=prompt_strength,
            prompt_reps=prompt_reps,
        )
        query_embeds = self.get_query_embeddings(reference_image, source_subject_category)
        text_embeddings = self.encode_prompt(query_embeds, prompt, device)
        do_classifier_free_guidance = guidance_scale > 1.0
        if do_classifier_free_guidance:
            max_length = self.text_encoder.text_model.config.max_position_embeddings

            uncond_input = self.tokenizer(
                [neg_prompt] * batch_size,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            uncond_embeddings = self.text_encoder(
                input_ids=uncond_input.input_ids.to(device),
                ctx_embeddings=None,
            )[0]

            text_embeddings = torch.cat([
                uncond_embeddings, # Content Ref
                uncond_embeddings, # Style Ref
                uncond_embeddings, # Target Uncond
                text_embeddings    # Target Cond                     
            ])

        scale_down_factor = 2 ** (len(self.unet.config.block_out_channels) - 1)

        extra_set_kwargs = {}
        self.scheduler.set_timesteps(num_inference_steps, **extra_set_kwargs)

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            # expand the latents if we are doing classifier free guidance
            register_time(self, t.item())
            do_classifier_free_guidance = guidance_scale > 1.0
            
            content_lat = content_latents[t].unsqueeze(0)
            style_lat = style_latents[t].unsqueeze(0)
            if do_classifier_free_guidance:
                latent_model_input = torch.cat([content_lat, style_lat] + [latents] * 2 ) 
            else:
                latent_model_input = latents
            latent_model_input = torch.tensor(latent_model_input, dtype=torch.float16)

            noise_pred = self.unet(
                latent_model_input,
                timestep=t,
                encoder_hidden_states=text_embeddings,
                down_block_additional_residuals=None,
                mid_block_additional_residual=None,
            )["sample"]

            # perform guidance
            if do_classifier_free_guidance:
                _, _, noise_pred_uncond, noise_pred_text = noise_pred.chunk(4)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_text - noise_pred_uncond)

            latents = self.scheduler.step(
                noise_pred,
                t,
                latents,
            )["prev_sample"]
            
        latents = (latents).half()
        image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)
        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)
