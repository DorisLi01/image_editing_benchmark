"""
MasaCtrl model wrapper
Mutual Self-Attention Control for image editing
"""
import sys
import os
sys.path.append('/home/lixiaotong/MasaCtrl')

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler

from masactrl.masactrl_utils import regiter_attention_editor_diffusers
from masactrl.masactrl import MutualSelfAttentionControl

from .base_model import BaseEditingModel


class MasaCtrlModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup MasaCtrl pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading MasaCtrl from {model_id}")

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        # Use DDIM scheduler
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)
        self.start_step = kwargs.get('start_step', 4)
        self.start_layer = kwargs.get('start_layer', 10)

    def ddim_inversion(self, image, prompt):
        """
        Perform DDIM inversion.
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
        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # DDIM inversion
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)

        latent = latents

        for t in timesteps:
            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
                ).sample

            # Inverse step
            alpha_prod_t = self.pipe.scheduler.alphas_cumprod[t]
            beta_prod_t = 1 - alpha_prod_t

            pred_original_sample = (latent - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

            # Get next timestep
            prev_t = t - self.pipe.scheduler.config.num_train_timesteps // self.num_steps
            alpha_prod_t_prev = self.pipe.scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else self.pipe.scheduler.final_alpha_cumprod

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
        Edit image using MasaCtrl.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"MasaCtrl editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: DDIM Inversion
        print("Performing DDIM inversion...")
        inverted_latent = self.ddim_inversion(image, source_prompt)

        # Step 2: Register MasaCtrl editor
        editor = MutualSelfAttentionControl(
            start_step=self.start_step,
            start_layer=self.start_layer
        )
        regiter_attention_editor_diffusers(self.pipe.unet, editor)

        # Step 3: Generate with target prompt
        print("Generating with MasaCtrl...")

        # Get target embeddings
        text_inputs = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Denoise
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            latent_model_input = self.pipe.scheduler.scale_model_input(latent, t)

            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=target_embeddings
                ).sample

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
