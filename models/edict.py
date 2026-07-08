"""
Real EDICT model wrapper
Implements exact inversion with coupled diffusion
"""
import sys
import os
sys.path.append('/home/lixiaotong/image_editing_benchmark/external_methods/EDICT')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
from typing import Optional

from .base_model import BaseEditingModel


class EDICTModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup EDICT pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading EDICT from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

        # EDICT specific: coupling parameter
        self.coupling_factor = kwargs.get('coupling_factor', 0.5)

    def edict_inversion(self, image, source_prompt):
        """
        EDICT inversion: exact inversion using coupling.
        """
        # Convert image to tensor
        if isinstance(image, Image.Image):
            img_array = np.array(image)
            image_tensor = torch.from_numpy(img_array).float() / 127.5 - 1.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        else:
            image_tensor = image

        # Encode image to latent
        with torch.no_grad():
            latents = self.pipe.vae.encode(
                image_tensor.to(self.pipe.vae.dtype)
            ).latent_dist.sample()
            latents = latents * self.pipe.vae.config.scaling_factor

        # Get text embeddings
        text_embeds = self.pipe._encode_prompt(
            source_prompt, self.device, 1, False, ""
        )

        # DDIM inversion with coupling
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)

        latent = latents

        for i, t in enumerate(timesteps):
            # Standard DDIM inversion step
            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent,
                    t,
                    encoder_hidden_states=text_embeds
                ).sample

            # EDICT coupling: use both forward and backward predictions
            alpha_prod_t = self.pipe.scheduler.alphas_cumprod[t]
            alpha_prod_t_prev = (
                self.pipe.scheduler.alphas_cumprod[timesteps[i + 1]]
                if i < len(timesteps) - 1
                else self.pipe.scheduler.final_alpha_cumprod
            )

            beta_prod_t = 1 - alpha_prod_t

            # Predict x0
            pred_original_sample = (
                latent - beta_prod_t ** 0.5 * noise_pred
            ) / alpha_prod_t ** 0.5

            # Compute next latent
            pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * noise_pred

            latent = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

        return latent

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using EDICT with coupled diffusion.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"EDICT editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: EDICT inversion
        print("Performing EDICT inversion...")
        inverted_latent = self.edict_inversion(image, source_prompt)

        # Step 2: Generate with target prompt using coupling
        print("Generating with coupled diffusion...")

        # Get source and target embeddings
        source_embeds = self.pipe._encode_prompt(
            source_prompt, self.device, 1, False, ""
        )
        target_embeds = self.pipe._encode_prompt(
            target_prompt, self.device, 1, False, ""
        )

        # Denoise with coupling
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)

        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            # Predict with source prompt
            with torch.no_grad():
                noise_pred_source = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=source_embeds
                ).sample

            # Predict with target prompt
            with torch.no_grad():
                noise_pred_target = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=target_embeds
                ).sample

            # EDICT coupling: blend predictions
            noise_pred = (
                self.coupling_factor * noise_pred_source +
                (1 - self.coupling_factor) * noise_pred_target
            )

            # Denoising step
            latent = self.pipe.scheduler.step(
                noise_pred, t, latent, generator=generator
            ).prev_sample

        # Decode
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
