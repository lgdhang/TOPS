from transformers import CLIPTextModel, CLIPTokenizer, logging
from diffusers import PNDMScheduler

logging.set_verbosity_error()

import os
import torch
import argparse
import torch.nn as nn

from pathlib import Path
from pnp_utils_style import *
import torchvision.transforms as T
from typing import Literal, List, Optional, Union
from dataclasses import dataclass
from preprocess_style import get_timesteps, Preprocess
from pnp_style import PNP, BLIP
from torchvision import transforms
from PIL import Image
from diffusers.pipelines import BlipDiffusionPipeline
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
import random
import numpy as np


extend_style = ""

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_image_paths(path: Path) -> list[Path]:
    """Verify and return a list of valid image file paths"""
    valid_extensions = {'.jpg', '.jpeg', '.png'}
    files = sorted([
        f for f in path.glob('*')
        if f.is_file() and f.suffix.lower() in valid_extensions
    ])
    if not files:
        raise ValueError(f"No valid images found in: {path}")
    return files


@dataclass
class Config:
    # Path Arguments
    content_path: str = 'images/content'
    style_path: str = 'images/style'
    output_dir: str = 'output'

    # Model Arguments
    sd_version: Literal['1.5', '2.0', '2.1'] = '2.1'
    device: str = 'cuda'

    seed: int = 1

    # Style Transfer Arguments
    alpha: float = 0.1   # 0.1
    inversion_prompt: str = ''
    extract_reverse: bool = False

    # Sampling Arguments
    ddpm_steps: int = 1000
    ddim_steps: int = 50
    steps_to_save: int = 1000


def parse_arguments() -> Config:
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_path', type=str, default='images/content')
    parser.add_argument('--style_path', type=str, default='images/style')
    parser.add_argument('--output_dir', type=str, default='output')

    parser.add_argument(
        '--sd_version', type=str, default='2.1',
        choices=['1.5', '2.0', '2.1'],
        help="stable diffusion version")
    parser.add_argument('--device', type=str, default="cuda")

    parser.add_argument('--seed', type=int, default=1)

    parser.add_argument('--alpha', type=float, default=0.1)           
    parser.add_argument('--inversion_prompt', type=str, default='')
    parser.add_argument(
        '--extract_reverse', default=False, 
        action='store_true', 
        help="extract features during the denoising process")
    
    parser.add_argument('--ddpm_steps', type=int, default=1000)
    parser.add_argument('--ddim_steps', type=int, default=50)
    parser.add_argument('--steps_to_save', type=int, default=1000)

    args = parser.parse_args()
    config = Config(**vars(args))
    return config


def run(opt: Config) -> None:
    # model loading
    model_key = "blipdiffusion"
    blip_diffusion_pipe = BLIP.from_pretrained(
        model_key, 
        torch_dtype=torch.float16,
        safety_checker=None).to("cuda")
    
    # set scheduler
    scheduler = PNDMScheduler.from_pretrained(model_key, subfolder="scheduler")
    scheduler.set_timesteps(opt.ddpm_steps)

    # process data paths
    content_folder = Path(opt.content_path)
    content_files = get_image_paths(content_folder)
    style_folder = Path(opt.style_path)
    style_files = get_image_paths(style_folder)

    # create output path
    extraction_path = "latents_reverse" if opt.extract_reverse else "latents_forward"
    base_save_path = Path(opt.output_dir) / extraction_path
    base_save_path.mkdir(exist_ok=True, parents=True)

    pnp = PNP(blip_diffusion_pipe, opt)

    timesteps_to_save, _ = get_timesteps(
        scheduler, 
        num_inference_steps=opt.ddpm_steps,
        strength=1.0,
    )
    if opt.steps_to_save < opt.ddpm_steps:
        timesteps_to_save = timesteps_to_save[-opt.steps_to_save:]
    
    model = Preprocess(
            blip_diffusion_pipe, 
            opt.device, 
            scheduler=scheduler, 
            sd_version=opt.sd_version, 
        )

    all_content_latents = []
    for content_file in content_files:     
        seed_everything(opt.seed)
                
        save_path = os.path.join(
            base_save_path, 
            os.path.splitext(os.path.basename(content_file))[0]
        )
        os.makedirs(save_path, exist_ok=True)
        check_path = os.path.join(save_path, 'noisy_latents_0.pt')

        if not os.path.exists(check_path):
            print(f"No available latents, start extraction for {content_file}")
            _, content_latents = model.extract_latents(
                data_path=content_file,
                num_steps=opt.ddpm_steps,
                save_path=save_path,
                timesteps_to_save=timesteps_to_save,
                inversion_prompt=opt.inversion_prompt,
                extract_reverse=opt.extract_reverse
            )
        else:
            content_latents = []
            for t in range(opt.ddpm_steps):
                latents_path = os.path.join(save_path, f'noisy_latents_{t}.pt')
                if os.path.exists(latents_path):
                    content_latents.append(torch.load(latents_path))
            content_latents = torch.cat(content_latents, dim=0).to("cuda")
        all_content_latents.append(content_latents)

        all_style_latents = []
        for style_file in style_files:
            
            save_path = os.path.join(
                base_save_path, 
                os.path.splitext(os.path.basename(style_file))[0]
            )
            os.makedirs(save_path, exist_ok=True)
            check_path = os.path.join(save_path, f'noisy_latents_0.pt')

            if not os.path.exists(check_path):
                print(f"No available latents, start extraction for {style_file}")
                model.scheduler.set_timesteps(opt.ddpm_steps)

                _, style_latents = model.extract_latents(
                    data_path=style_file,
                    num_steps=opt.ddpm_steps,
                    save_path=save_path,
                    timesteps_to_save=timesteps_to_save,
                    inversion_prompt=opt.inversion_prompt,
                    extract_reverse=opt.extract_reverse
                )
            else:
                style_latents = []
                for t in range(int(opt.ddpm_steps)):   
                    latents_path = os.path.join(save_path, f'noisy_latents_{t}.pt')
                    if os.path.exists(latents_path):
                        style_latents.append(torch.load(latents_path))
                style_latents = torch.cat(style_latents, dim=0).to("cuda")
            all_style_latents.append(style_latents)
            
        
    for content_latents, content_file in zip(all_content_latents, content_files):
        for style_latents, style_file in zip(all_style_latents, style_files):
            pnp.run_pnp(
                content_latents, 
                style_latents, 
                style_file, 
                content_fn=content_file, 
                style_fn=style_file
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cfg = parse_arguments()
    run(cfg)
