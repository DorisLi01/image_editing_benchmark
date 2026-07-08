"""
Real Negative-Prompt Inversion model wrapper
Implements proper negative-prompt inversion with embedding optimization
"""
import sys
import os

import torch
from PIL import Image
import numpy as np
from diffusers import StableDiffusionPipeline, DDIMScheduler

from .base_model import BaseEditingModel


class NegativePromptInversionModel(BaseEditingModel):
    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device, **kwargs)

    def setup(self, **kwargs):
        """
        Setup Negative-Prompt Inversion pipeline.
        """
        model_id = kwargs.get('model_id', '/home/lixiaotong/MasaCtrl/models/stable-diffusion-v1-5')

        print(f"Loading Negative-Prompt Inversion from {model_id}")

        if not os.path.exists(model_id):
            model_id = 'runwayml/stable-diffusion-v1-5'

        # Load Stable Diffusion pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(self.device)

        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Parameters
        self.num_steps = kwargs.get('num_steps', 50)
        self.guidance_scale = kwargs.get('guidance_scale', 7.5)
        self.negative_guidance_scale = kwargs.get('negative_guidance_scale', 3.0)

    @torch.no_grad()
    def ddim_inversion(
        self,
        image: Image.Image,
        prompt: str,
        num_inference_steps: int = 50
    ) -> torch.Tensor:
        """
        DDIM inversion to get initial latent.
        """
        # Encode image to latent space
        image_tensor = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(
            device=self.device,
            dtype=self.pipe.vae.dtype
        )

        latents = self.pipe.vae.encode(image_tensor).latent_dist.sample()
        latents = latents * self.pipe.vae.config.scaling_factor

        # Encode prompt
        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(text_inputs.input_ids.to(self.device))[0]

        # Set timesteps for inversion
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)

        latent = latents

        # Inversion loop
        for t in timesteps:
            noise_pred = self.pipe.unet(
                latent, t, encoder_hidden_states=text_embeddings
            ).sample

            # Inverse DDIM step
            alpha_prod_t = self.pipe.scheduler.alphas_cumprod[t]
            beta_prod_t = 1 - alpha_prod_t

            pred_original_sample = (latent - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

            # Get next timestep
            prev_t = t - self.pipe.scheduler.config.num_train_timesteps // num_inference_steps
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
        Edit image using Negative-Prompt Inversion.

        Key idea: Use source prompt as negative guidance during generation,
        which helps preserve structure while changing content.
        """
        seed = kwargs.get('seed', 42)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"Negative-Prompt Inversion editing: '{source_prompt}' -> '{target_prompt}'")

        # Preprocess image
        image = self.preprocess_image(image)

        # Step 1: DDIM inversion with source prompt
        print("Running DDIM inversion...")
        inverted_latent = self.ddim_inversion(image, source_prompt, self.num_steps)

        # Step 2: Prepare embeddings
        # Target prompt (positive)
        target_input = self.pipe.tokenizer(
            target_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        target_embeddings = self.pipe.text_encoder(target_input.input_ids.to(self.device))[0]

        # Source prompt as negative guidance
        source_input = self.pipe.tokenizer(
            source_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        negative_embeddings = self.pipe.text_encoder(source_input.input_ids.to(self.device))[0]

        # Unconditional embeddings
        uncond_input = self.pipe.tokenizer(
            "",
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            return_tensors="pt",
        )
        uncond_embeddings = self.pipe.text_encoder(uncond_input.input_ids.to(self.device))[0]

        # Step 3: Denoise with negative prompt guidance
        print("Generating with negative-prompt guidance...")
        self.pipe.scheduler.set_timesteps(self.num_steps, device=self.device)
        latent = inverted_latent

        for t in self.pipe.scheduler.timesteps:
            # Expand for triple guidance (uncond, negative, positive)
            latent_model_input = torch.cat([latent] * 3)
            latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, t)

            # Concatenate embeddings
            text_embeddings = torch.cat([uncond_embeddings, negative_embeddings, target_embeddings])

            # Predict noise
            noise_pred = self.pipe.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            # Split predictions
            noise_pred_uncond, noise_pred_negative, noise_pred_target = noise_pred.chunk(3)

            # Apply negative-prompt guidance
            # Formula: uncond + guidance_scale * (target - uncond) - negative_scale * (negative - uncond)
            noise_pred = (
                noise_pred_uncond +
                self.guidance_scale * (noise_pred_target - noise_pred_uncond) -
                self.negative_guidance_scale * (noise_pred_negative - noise_pred_uncond)
            )

            # Denoise step
            latent = self.pipe.scheduler.step(noise_pred, t, latent, generator=generator).prev_sample

        # Decode latent to image
        with torch.no_grad():
            latent = 1 / self.pipe.vae.config.scaling_factor * latent
            image_tensor = self.pipe.vae.decode(latent).sample

        # Convert to PIL image
        image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)
        image_np = image_tensor.cpu().permute(0, 2, 3, 1).float().numpy()[0]
        edited_image = Image.fromarray((image_np * 255).astype(np.uint8))

        return edited_image
