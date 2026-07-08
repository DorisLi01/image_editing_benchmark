"""
Real Null-Text Inversion (NTI) model wrapper
Implements DDIM inversion for image editing
"""
import sys
import os
sys.path.append('/home/lixiaotong/image_editing_benchmark/external_methods/prompt-to-prompt')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler
from diffusers.utils import load_image

from .base_model import BaseEditingModel


class NTIModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup Null-Text Inversion pipeline with DDIM inversion.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading NTI with DDIM Inversion from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        # Use DDIM scheduler for inversion
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Create inverse scheduler for DDIM inversion
        self.inverse_scheduler = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)

    def ddim_inversion(self, image, source_prompt):
        """
        Perform DDIM inversion to get initial latent.
        """
        # Encode image to latent
        latents = self.pipe.vae.encode(
            image.to(self.pipe.vae.dtype)
        ).latent_dist.sample()
        latents = latents * self.pipe.vae.config.scaling_factor

        # Get text embeddings
        text_inputs = self.pipe.tokenizer(
            source_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # DDIM inversion loop
        self.inverse_scheduler.set_timesteps(self.num_steps, device=self.device)

        latent = latents
        for t in self.inverse_scheduler.timesteps:
            # Predict noise
            latent_model_input = self.inverse_scheduler.scale_model_input(latent, t)
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            # Inverse step
            latent = self.inverse_scheduler.step(noise_pred, t, latent).prev_sample

        return latent

    def edit_image(
        self,
        image: Image.Image,
        source_prompt: str,
        target_prompt: str,
        **kwargs
    ) -> Image.Image:
        """
        Edit image using Null-Text Inversion with DDIM inversion.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"NTI editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Convert to tensor
        image_tensor = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        # Perform DDIM inversion
        print("Performing DDIM inversion...")
        inverted_latent = self.ddim_inversion(image_tensor, source_prompt)

        # Get target text embeddings
        text_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Denoise with target prompt
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            # Predict noise with target prompt
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=target_embeddings
            ).sample

            # Denoising step
            latent = self.pipe.scheduler.step(
                noise_pred, t, latent, generator=generator
            ).prev_sample

        # Decode latent to image
        latent = latent / self.pipe.vae.config.scaling_factor
        with torch.no_grad():
            image_output = self.pipe.vae.decode(latent).sample

        # Convert to PIL
        image_output = (image_output / 2 + 0.5).clamp(0, 1)
        image_output = image_output.cpu().permute(0, 2, 3, 1).numpy()[0]
        edited_image = Image.fromarray((image_output * 255).astype(np.uint8))

        return edited_image
